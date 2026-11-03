// Lean compiler output
// Module: TensorEngine.Proofs.Coefficients.DeepTransformerAdam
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
lean_object* l_Rat_neg(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "std[embed]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "eps_norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "gain[ln_attn]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "std[W_q]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "std[W_k]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "blocks"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "std[W_o]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "std[W_v]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "gain[ln_mlp]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "std[W_down]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "std[W_up]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "size[d_model]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "classes[vocab]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "eps"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "gain[ln_f]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "keys"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "std[unembed]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "eta"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "size[head_dim]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "gain[q_norm]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "gain[k_norm]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "size[d_ff]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__21_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__21_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__20_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__22_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__19_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__23_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__24_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__18_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__24_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__25_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__17_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__25_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__16_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__26_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__15_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__27_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__14_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__28_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__29_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__13_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__29_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__30_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__31_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__31_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__32_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__32_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__33_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__33_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__34_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__34_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__35_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__36_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__36_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__37_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__38_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__38_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__39_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__39_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__40 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__40_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__40_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__41_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__41_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__42_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__42_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__43_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__52;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__53_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__53;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__54;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__56;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__58;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__59;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__60;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__61_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__61;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__62;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__63_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__63;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__64_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__64;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__65_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__65;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__66_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__66;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__67_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__67;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__68_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__68;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__69_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__69;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__70_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__70;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__71_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__71;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__72_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__72;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__73_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__73;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__74_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__74;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__75_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__75;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__76_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__76;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__77_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__77;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__78_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__78;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__79_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__79;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__80_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__80;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__81_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__81;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__82_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__82;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__83_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__83;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__84_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__84;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__85_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__85;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 39, .m_capacity = 39, .m_length = 38, .m_data = "sigma[embed]: ms(embed) at init, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__86 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__86_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__87 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__87_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__87_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__87_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__88 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__88_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__90_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__90;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__91_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__91;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__92_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__92;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 49, .m_capacity = 49, .m_length = 48, .m_data = "sigma[ln_attn]: ms(ln_attn) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__93 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__93_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__95_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__95;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__97_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__97 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__97_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__88_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__97_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__99_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__99 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__99_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__100_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__100;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__101_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__101;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__103_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__103 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__103_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__104_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__103_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__103_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__104 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__104_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__106_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__106;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__107_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__107;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__108_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__108;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__110_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__110;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__111_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 41, .m_capacity = 41, .m_length = 40, .m_data = "sigma[W_q]: ms(W_q) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__111 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__111_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__112_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(3) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__112 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__112_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__113_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__112_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__112_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__113 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__113_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__114_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__114;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__115_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__115;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__116_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__116;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__117_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__117;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__120_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__120;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__121_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 41, .m_capacity = 41, .m_length = 40, .m_data = "sigma[W_k]: ms(W_k) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__121 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__121_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__122_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__122 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__122_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__123_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__122_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__122_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__123 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__123_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__124_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__124;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__125_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__125;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__126_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 173, .m_capacity = 173, .m_length = 172, .m_data = "mu[W_v]: ms(change of attn at fixed probabilities = k dW x_bar, x_bar = sum_j p_j ln_attn_j; at most the largest change of W_v over the visible keys) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__126 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__126_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__127_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__127 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__127_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__128_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__127_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__104_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__128 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__128_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__129_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__129 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__129_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__130_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__129_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__129_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__130 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__130_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__131_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__128_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__130_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__131 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__131_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__132_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(7) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__132 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__132_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__133_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__132_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__132_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__133 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__133_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__134_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__131_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__133_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__134 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__134_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__135_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__88_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__134_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__135 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__135_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__137_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__137;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__138_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(8) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__138 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__138_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__138_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__138_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__140_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__140;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__141_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(9) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__141 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__141_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__142_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__141_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__141_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__142 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__142_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__143_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__143;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__144_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(10) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__144 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__144_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__145_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__144_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__144_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__145 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__145_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__146_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__146;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__147_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__147;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__148_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__104_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__130_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__148 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__148_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__149_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__148_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__133_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__149 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__149_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__150_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__150;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__151_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__151;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__152_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__152;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__153_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__153;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__154_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__154;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__156_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__156;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__158_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__158;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__159_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__159;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__160_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__160;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__161_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__161;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__163_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__163;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__165_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__165;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__166_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__166;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__167_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__167;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__168_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__168;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__169_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__169;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__170_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__170;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__171_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__171;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__172_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__172;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__173_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__173;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__174_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__174;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__176_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__176;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__177_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__177;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__178_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__178;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__179_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__179;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__181_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__181;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__182_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__182;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__183_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__183;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__184_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__184;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__185_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__185;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__186_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__186;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__187_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__187;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__188_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__188;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__189_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__189;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__190_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__190;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__191_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__191;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__192_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__192;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__193_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__193;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__194_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__194;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__195_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__195;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(11) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__198_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__198;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__202_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__202;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__203_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__203;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__204_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__204;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__205_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__205;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__206_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__206;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__207_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__207;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__208_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__208;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__210_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__210;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__211_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(12) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__211 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__211_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__212_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__211_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__212 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__212_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__213_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 4}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__212_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__213 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__213_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__215_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__215;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__216_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__216;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__217_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__217;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__218_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__218;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__219_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__219;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__222_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__222;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__223_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__223;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(13) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__225_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__225;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__226_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__103_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__226 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__226_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__227_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__227;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__228_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(14) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__228 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__228_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__229_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__228_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__229 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__229_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__230_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__230;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__231_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(15) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__231 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__231_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__232_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__232;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__233_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__233;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__234_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__129_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__234 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__234_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__235_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__235;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__236_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(16) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__236 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__236_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__236_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__238_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__238;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__239_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__239;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__240_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__240;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__241_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__241;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__243_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__243;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__244_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__244;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__246_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__246;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__248_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__248;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1)),((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__250_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__250;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__252_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__252;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__253_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__104_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__253 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__253_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__254_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__254;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__255_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__228_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__228_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__255 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__255_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__256_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__255_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__256 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__256_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__257_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__257;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__258_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__258;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__259_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__130_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__259 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__259_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__260_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__260;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__261_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__236_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__236_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__261 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__261_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__262_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__261_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__262 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__262_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__263_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__263;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__264_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__264;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__265_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__265;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__266_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__266;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__267_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__267;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__269_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__269;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__270_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(17) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__270 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__270_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__270_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__270_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__272_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__272;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__273_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__273;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__274_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__231_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__274 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__274_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__275_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__275;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__276_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__276;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__277_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__277;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__278_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__278;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__279_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__279;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__280_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__280;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__281_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__281;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__282_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__282;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__283_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__283;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__284_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 87, .m_capacity = 87, .m_length = 86, .m_data = "mu[W_v] side: depth reverse-triangle bracket > 0 for every depth ratio N >= L0 = 16384"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__284 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__284_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__285_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__285;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__286_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__286;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__287_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__287;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__288_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__288;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__289_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__289;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__290_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__290;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__291_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__291;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__292_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__292;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__293_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__293;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__294_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__294;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__295_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__295;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__296_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__296;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__297_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 41, .m_capacity = 41, .m_length = 40, .m_data = "sigma[W_v]: ms(W_v) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__297 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__297_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__298_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__298;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__299_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__299;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__300_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "sigma[q_norm]: ms(q_norm) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__300 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__300_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__301_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__301;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__302_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__302;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__303_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__303;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__304_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__304;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__305_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__305;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__306_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__306;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__307_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__307;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__308_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__308;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__309_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__309;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__310_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__310;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__311_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__311;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__313_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__313;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__314_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__314;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__315_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__315;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__316_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__316;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__317_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__317;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__318_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__318;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__319_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__319;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__320_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__320;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__321_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__321;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__322_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__322;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__323_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__323;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__324_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__324;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__325_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(18) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__325 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__325_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__326_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__326;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__327_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__327;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__328_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__112_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__328 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__328_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__329_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__329;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__330_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__330;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__331_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__331;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__332_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(19) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__332 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__332_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__333_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__332_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__332_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__333 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__333_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__334_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__334;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__335_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__335;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__336_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__336;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__337_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__337;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__338_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__338;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__339_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__339;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__340_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__340;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__341_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__341;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__342_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "sigma[k_norm]: ms(k_norm) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__342 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__342_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__343_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__122_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__343 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__343_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__344_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__344;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__345_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__345;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__346_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__346;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__347_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(20) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__347 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__347_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__348_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__347_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__347_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__348 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__348_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__349_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__349;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__350_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__350;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__351_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 59, .m_capacity = 59, .m_length = 58, .m_data = "mu[W_o]: ms(change of W_o = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__351 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__351_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__353_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__353;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__354_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__354;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__355_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__355;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__356_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__356;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__357_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__357;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__359_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__359;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__360_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__360;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__361_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__361;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__362_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__362;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__363_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__363;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__364_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__364;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__365_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__365;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__367_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__367;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__368_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__368;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__369_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__369;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__370_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__370;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__371_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__371;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__372_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__372;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__373_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__373;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__374_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__374;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__375_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__375;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__376_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__376;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__377_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__377;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__378_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__378;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__379_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__379;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__380_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__380;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__381_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__381;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__382_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__382;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__383_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__383;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__384_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__384;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__385_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__132_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__385 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__385_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__386_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__386;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__387_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__387;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__388_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__388;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__389_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__389;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__390_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__390;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__391_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__391;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__392_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__392;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__393_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__393;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__394_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__394;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__395_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__395;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__396_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__396;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__397_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__397;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__398_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__398;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__399_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__399;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__400_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__133_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__400 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__400_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__401_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__401;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__402_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__402;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__403_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__403;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__404_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__404;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__405_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__405;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__406_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__406;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__407_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__407;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__408_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__408;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__409_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__409;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__410_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__410;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__411_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__411;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__412_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__412;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__413_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__413;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__414_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__414;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__415_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__415;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__416_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__416;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__417_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__417;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__418_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__418;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__419_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__419;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__420_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 87, .m_capacity = 87, .m_length = 86, .m_data = "mu[W_o] side: depth reverse-triangle bracket > 0 for every depth ratio N >= L0 = 16384"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__420 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__420_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__421_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__421;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__422_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 41, .m_capacity = 41, .m_length = 40, .m_data = "sigma[W_o]: ms(W_o) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__422 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__422_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__423_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__423;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__424_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__424;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__425_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__425;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__426_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__426;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__427_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__427;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__428_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__428;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__430_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__430;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__431_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__431;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__432_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 71, .m_capacity = 71, .m_length = 70, .m_data = "mu[ln_mlp]: ms(change of ln_mlp = k dg * x_hat) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__432 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__432_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__433_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__433;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__434_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__434;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__435_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__435;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__436_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__436;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__437_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__437;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__438_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__438;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__439_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__439;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__440_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__440;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__441_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__441;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__442_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__442;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__443_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__443;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__444_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__444;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__445_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__445;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__446_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__446;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__447_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__447;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__448_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__448;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__449_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__449;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__450_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__450;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__451_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__451;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__452_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__452;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__453_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__141_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__453 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__453_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__454_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__454;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__455_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__144_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__455 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__455_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__456_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__456;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__457_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__457;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__458_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__458;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__459_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__459;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__460_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__460;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__461_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__461;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__462_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__462;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__463_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__463;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__464_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__464;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__465_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__465;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__466_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__142_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__466 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__466_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__467_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__467;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__468_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__145_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__468 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__468_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__469_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__469;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__470_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__470;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__471_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__471;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__472_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__472;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__473_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__473;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__474_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__474;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__475_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__475;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__476_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__476;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__477_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__477;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__478_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__478;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__479_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__479;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__480_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__480;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__481_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__481;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__482_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__482;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__483_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__483;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__484_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__484;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__485_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__485;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__486_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__486;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__487_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "sigma[ln_mlp]: ms(ln_mlp) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__487 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__487_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__488_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__488;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__489_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__489;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__490_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 61, .m_capacity = 61, .m_length = 60, .m_data = "mu[W_up]: ms(change of W_up = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__490 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__490_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__491_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__491;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__492_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__492;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__493_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__493;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__494_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__494;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__495_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__495;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__496_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__496;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__497_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__497;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__498_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__498;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__499_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__499;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__500_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__500;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__501_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__501;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__502_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__502;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__503_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__138_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__503 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__503_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__504_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__504;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__505_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(21) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__505 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__505_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__506_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__506;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__507_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__507;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__508_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__508;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__509_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__509;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__510_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__510;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__511_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__511;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__512_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__512;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__513_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__513;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__514_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__514;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__515_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__515;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__516_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__516;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__517_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__517;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__518_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__518;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__519_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__519;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__520_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__520 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__520_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__521_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__521;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__522_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__522;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__523_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__523;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__524_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__524;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__525_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__525;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__526_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__526;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__527_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__527;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__528_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__528;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__529_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__529;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__530_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__530;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__531_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__531;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__532_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__532;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__533_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__533 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__533_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__534_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__534;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__535_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__535;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__536_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__536;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__537_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__537;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__538_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__538;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__539_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__539;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__540_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__540;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__541_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__541;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__542_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 43, .m_capacity = 43, .m_length = 42, .m_data = "sigma[W_up]: ms(W_up) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__542 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__542_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__543_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__543;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__544_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__544;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__545_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 65, .m_capacity = 65, .m_length = 64, .m_data = "mu[W_down]: ms(change of W_down = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__545 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__545_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__546_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__546;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__547_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__547;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__548_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__548;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__549_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__549;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__550_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__550;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__551_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__551;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__552_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__552;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__553_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__553;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__554_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__554;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__555_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__555;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__556_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__556;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__557_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__557;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__558_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__558;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__559_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__559;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__560_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__560;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__561_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__561;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__562_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__562;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__563_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__563;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__564_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__564;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__565_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__565;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__566_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__566;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__567_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__567;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__568_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__568;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__569_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__569;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__570_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__570;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__571_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__571;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__572_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__572;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__573_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__573;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__574_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__574;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__575_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__575;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__576_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__505_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__505_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__576 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__576_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__577_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__577;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__578_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__578;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__579_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__579;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__580_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__580;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__581_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__581;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__582_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__582;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__583_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__583;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__584_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__584;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__585_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__585;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__586_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "sigma[W_down]: ms(W_down) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__586 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__586_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__587_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__587;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__588_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__588;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__589_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__589;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__590_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__590;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__591_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__591;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__592_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__592;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__593_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__593;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__594_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__594;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__595_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__595;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__596_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 67, .m_capacity = 67, .m_length = 66, .m_data = "mu[ln_f]: ms(change of ln_f = k dg * x_hat) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__596 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__596_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__597_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__597;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__598_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__598;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__599_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__599;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__600_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__600;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__601_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__601;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__602_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__602;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__603_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__603;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__604_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__604;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__605_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__605;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__606_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__606;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__607_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__607;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__608_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__608;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__609_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__609;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__610_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__610;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__611_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__611;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__612_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__612;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__613_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__613;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__614_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__614;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__615_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__615;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__616_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__616;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__617_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__617;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__618_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__618;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__619_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__619;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__620_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__620;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__621_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__621;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__622_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__622;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__623_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 43, .m_capacity = 43, .m_length = 42, .m_data = "sigma[ln_f]: ms(ln_f) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__623 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__623_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__624_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__624;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__625_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__625;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__626_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 67, .m_capacity = 67, .m_length = 66, .m_data = "mu[unembed]: ms(change of unembed = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__626 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__626_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__627_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__627;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__628_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__628;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__629_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__629;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__630_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__630;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__631_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__631;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__632_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__632;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__633_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__633;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__634_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__634;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__635_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__635;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__636_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__636;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__637_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__637;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__638_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__638;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__639_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__639;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__640_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__640;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__641_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__641;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__642_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__642;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__643_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__643;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__644_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__211_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__211_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__644 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__644_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__645_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__645;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__646_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__646;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__647_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__647;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__648_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__648;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__649_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__649;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__650_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__650;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__651_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__651;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__652_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__652 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__652_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__653_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__653;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__654_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__654;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__655_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__655;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__656_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__656;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__657_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__657;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__658_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__658;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__659_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__659;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__660_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__660;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__661_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__661;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__662_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__662;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__663_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__663;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__664_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 113, .m_capacity = 113, .m_length = 112, .m_data = "sigma[unembed]: ms(change of unembed = W (F(s + k ds) - F(s)) through the update of ln_f) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__664 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__664_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__665_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__665;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__666_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__666;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__667_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__667;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__668_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__668;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__669_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__669;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__670_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__670;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__671_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__671;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__672_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__672;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__673_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__673;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__674_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__674;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__675_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__675;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__676_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__676;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__677_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__677;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__678_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__678;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__679_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__679;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__680_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__680;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__681_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__681;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__682_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__682;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__683_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__683;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__684_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__684;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__685_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__685;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__686_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__686;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__687_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__687;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__688_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__688;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__689_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 91, .m_capacity = 91, .m_length = 90, .m_data = "sigma[unembed] side: k E|u| E|x| - eps > 0 (Adam step 1 sign-like on the gradient entries)"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__689 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__689_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__690_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__690;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__691_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__691;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__692_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__692;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__693_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__693;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__694_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__694;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__695_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__695;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__696_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__696;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__697_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__697;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__698_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__698;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__699_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__699;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__700_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__700;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__701_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__701;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__702_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__702;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__703_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__703;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__704_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "alpha[scores]: ms(scores) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__704 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__704_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__705_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__705;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__706_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__706;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__707_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__707;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__708_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__708;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__709_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__709;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__710_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__710;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__711_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__711;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__712_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__712;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__713_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__713;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__714_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__714;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__715_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__715;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__716_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__716;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__717_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__717;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__718_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__718;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__719_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__719;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__720_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__720;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__721_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__721;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__722_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__722;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__723_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__723;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__724_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__724;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__725_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__725;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__726_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__726;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__727_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__727;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__728_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__728;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__729_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__729;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__730_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__730;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__731_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__731;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__732_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__732;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__733_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__733;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__734_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__734;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__735_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__735;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__736_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__736;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__737_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__737;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__738_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__738;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__739_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__739;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__740_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__740;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__741_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__741;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__742_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__742;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__743_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__743;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__744_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__744;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate;
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; 
v___x_89_ = lean_unsigned_to_nat(1u);
v___x_90_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_89_);
return v___x_90_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; 
v___x_91_ = lean_unsigned_to_nat(2u);
v___x_92_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_91_);
return v___x_92_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46(void){
_start:
{
lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; 
v___x_93_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45);
v___x_94_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_95_ = l_Rat_div(v___x_94_, v___x_93_);
return v___x_95_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47(void){
_start:
{
lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; 
v___x_96_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45);
v___x_97_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46);
v___x_98_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_98_, 0, v___x_97_);
lean_ctor_set(v___x_98_, 1, v___x_96_);
return v___x_98_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48(void){
_start:
{
lean_object* v___x_99_; lean_object* v___x_100_; 
v___x_99_ = lean_unsigned_to_nat(0u);
v___x_100_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_99_);
return v___x_100_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__49(void){
_start:
{
lean_object* v___x_101_; lean_object* v___x_102_; 
v___x_101_ = lean_cstr_to_nat("1000000000000");
v___x_102_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_101_);
return v___x_102_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__50(void){
_start:
{
lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; 
v___x_103_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__49);
v___x_104_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_105_ = l_Rat_div(v___x_104_, v___x_103_);
return v___x_105_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__51(void){
_start:
{
lean_object* v___x_106_; lean_object* v___x_107_; lean_object* v___x_108_; 
v___x_106_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__50, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__50_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__50);
v___x_107_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48);
v___x_108_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_108_, 0, v___x_107_);
lean_ctor_set(v___x_108_, 1, v___x_106_);
return v___x_108_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__52(void){
_start:
{
lean_object* v___x_109_; lean_object* v___x_110_; 
v___x_109_ = lean_unsigned_to_nat(1024u);
v___x_110_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_109_);
return v___x_110_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__53(void){
_start:
{
lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; 
v___x_111_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__52, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__52_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__52);
v___x_112_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_113_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_113_, 0, v___x_112_);
lean_ctor_set(v___x_113_, 1, v___x_111_);
return v___x_113_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__54(void){
_start:
{
lean_object* v___x_114_; lean_object* v___x_115_; 
v___x_114_ = lean_unsigned_to_nat(65536u);
v___x_115_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_114_);
return v___x_115_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55(void){
_start:
{
lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_116_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__54, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__54_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__54);
v___x_117_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_118_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_118_, 0, v___x_117_);
lean_ctor_set(v___x_118_, 1, v___x_116_);
return v___x_118_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__56(void){
_start:
{
lean_object* v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_119_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__54, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__54_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__54);
v___x_120_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45);
v___x_121_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_121_, 0, v___x_120_);
lean_ctor_set(v___x_121_, 1, v___x_119_);
return v___x_121_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57(void){
_start:
{
lean_object* v___x_122_; lean_object* v___x_123_; 
v___x_122_ = lean_unsigned_to_nat(100000000u);
v___x_123_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_122_);
return v___x_123_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__58(void){
_start:
{
lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; 
v___x_124_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57);
v___x_125_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_126_ = l_Rat_div(v___x_125_, v___x_124_);
return v___x_126_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__59(void){
_start:
{
lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; 
v___x_127_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__58, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__58_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__58);
v___x_128_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48);
v___x_129_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_129_, 0, v___x_128_);
lean_ctor_set(v___x_129_, 1, v___x_127_);
return v___x_129_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__60(void){
_start:
{
lean_object* v___x_130_; lean_object* v___x_131_; 
v___x_130_ = lean_unsigned_to_nat(10000u);
v___x_131_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_130_);
return v___x_131_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__61(void){
_start:
{
lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___x_134_; 
v___x_132_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__60, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__60_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__60);
v___x_133_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_134_ = l_Rat_div(v___x_133_, v___x_132_);
return v___x_134_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__62(void){
_start:
{
lean_object* v___x_135_; lean_object* v___x_136_; 
v___x_135_ = lean_unsigned_to_nat(10u);
v___x_136_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_135_);
return v___x_136_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__63(void){
_start:
{
lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_137_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__62, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__62_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__62);
v___x_138_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__61, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__61_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__61);
v___x_139_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_139_, 0, v___x_138_);
lean_ctor_set(v___x_139_, 1, v___x_137_);
return v___x_139_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__64(void){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_140_ = lean_box(0);
v___x_141_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55);
v___x_142_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_142_, 0, v___x_141_);
lean_ctor_set(v___x_142_, 1, v___x_140_);
return v___x_142_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__65(void){
_start:
{
lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; 
v___x_143_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__64, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__64_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__64);
v___x_144_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_145_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_145_, 0, v___x_144_);
lean_ctor_set(v___x_145_, 1, v___x_143_);
return v___x_145_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__66(void){
_start:
{
lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; 
v___x_146_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__65, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__65_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__65);
v___x_147_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_148_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_148_, 0, v___x_147_);
lean_ctor_set(v___x_148_, 1, v___x_146_);
return v___x_148_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__67(void){
_start:
{
lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_149_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__66, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__66_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__66);
v___x_150_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55);
v___x_151_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_151_, 0, v___x_150_);
lean_ctor_set(v___x_151_, 1, v___x_149_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__68(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; 
v___x_152_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__67, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__67_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__67);
v___x_153_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__63, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__63_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__63);
v___x_154_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_154_, 0, v___x_153_);
lean_ctor_set(v___x_154_, 1, v___x_152_);
return v___x_154_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__69(void){
_start:
{
lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; 
v___x_155_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__68, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__68_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__68);
v___x_156_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_157_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_157_, 0, v___x_156_);
lean_ctor_set(v___x_157_, 1, v___x_155_);
return v___x_157_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__70(void){
_start:
{
lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; 
v___x_158_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__69, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__69_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__69);
v___x_159_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55);
v___x_160_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_160_, 0, v___x_159_);
lean_ctor_set(v___x_160_, 1, v___x_158_);
return v___x_160_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__71(void){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; 
v___x_161_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__70, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__70_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__70);
v___x_162_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_163_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_163_, 0, v___x_162_);
lean_ctor_set(v___x_163_, 1, v___x_161_);
return v___x_163_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__72(void){
_start:
{
lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_164_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__71, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__71_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__71);
v___x_165_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__59, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__59_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__59);
v___x_166_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_166_, 0, v___x_165_);
lean_ctor_set(v___x_166_, 1, v___x_164_);
return v___x_166_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__73(void){
_start:
{
lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___x_169_; 
v___x_167_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__72, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__72_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__72);
v___x_168_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__56, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__56_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__56);
v___x_169_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_169_, 0, v___x_168_);
lean_ctor_set(v___x_169_, 1, v___x_167_);
return v___x_169_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__74(void){
_start:
{
lean_object* v___x_170_; lean_object* v___x_171_; lean_object* v___x_172_; 
v___x_170_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__73, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__73_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__73);
v___x_171_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__55);
v___x_172_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_172_, 0, v___x_171_);
lean_ctor_set(v___x_172_, 1, v___x_170_);
return v___x_172_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__75(void){
_start:
{
lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; 
v___x_173_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__74, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__74_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__74);
v___x_174_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_175_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_175_, 0, v___x_174_);
lean_ctor_set(v___x_175_, 1, v___x_173_);
return v___x_175_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__76(void){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; 
v___x_176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__75, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__75_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__75);
v___x_177_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_178_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_178_, 0, v___x_177_);
lean_ctor_set(v___x_178_, 1, v___x_176_);
return v___x_178_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__77(void){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; 
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__76, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__76_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__76);
v___x_180_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_181_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_181_, 0, v___x_180_);
lean_ctor_set(v___x_181_, 1, v___x_179_);
return v___x_181_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__78(void){
_start:
{
lean_object* v___x_182_; lean_object* v___x_183_; lean_object* v___x_184_; 
v___x_182_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__77, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__77_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__77);
v___x_183_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_184_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_184_, 0, v___x_183_);
lean_ctor_set(v___x_184_, 1, v___x_182_);
return v___x_184_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__79(void){
_start:
{
lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; 
v___x_185_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__78, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__78_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__78);
v___x_186_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_187_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_187_, 0, v___x_186_);
lean_ctor_set(v___x_187_, 1, v___x_185_);
return v___x_187_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__80(void){
_start:
{
lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; 
v___x_188_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__79, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__79_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__79);
v___x_189_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__53, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__53_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__53);
v___x_190_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_190_, 0, v___x_189_);
lean_ctor_set(v___x_190_, 1, v___x_188_);
return v___x_190_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__81(void){
_start:
{
lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; 
v___x_191_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__80, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__80_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__80);
v___x_192_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_193_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_193_, 0, v___x_192_);
lean_ctor_set(v___x_193_, 1, v___x_191_);
return v___x_193_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__82(void){
_start:
{
lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; 
v___x_194_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__81, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__81_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__81);
v___x_195_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_196_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_196_, 0, v___x_195_);
lean_ctor_set(v___x_196_, 1, v___x_194_);
return v___x_196_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__83(void){
_start:
{
lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; 
v___x_197_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__82, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__82_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__82);
v___x_198_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_199_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_199_, 0, v___x_198_);
lean_ctor_set(v___x_199_, 1, v___x_197_);
return v___x_199_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__84(void){
_start:
{
lean_object* v___x_200_; lean_object* v___x_201_; lean_object* v___x_202_; 
v___x_200_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__83, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__83_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__83);
v___x_201_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__51, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__51_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__51);
v___x_202_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_202_, 0, v___x_201_);
lean_ctor_set(v___x_202_, 1, v___x_200_);
return v___x_202_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__85(void){
_start:
{
lean_object* v___x_203_; lean_object* v___x_204_; lean_object* v___x_205_; 
v___x_203_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__84, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__84_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__84);
v___x_204_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__47);
v___x_205_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_205_, 0, v___x_204_);
lean_ctor_set(v___x_205_, 1, v___x_203_);
return v___x_205_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89(void){
_start:
{
lean_object* v___x_211_; lean_object* v___x_212_; 
v___x_211_ = lean_unsigned_to_nat(4u);
v___x_212_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_211_);
return v___x_212_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__90(void){
_start:
{
lean_object* v___x_213_; lean_object* v___x_214_; lean_object* v___x_215_; 
v___x_213_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89);
v___x_214_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_215_ = l_Rat_div(v___x_214_, v___x_213_);
return v___x_215_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__91(void){
_start:
{
lean_object* v___x_216_; lean_object* v___x_217_; lean_object* v___x_218_; 
v___x_216_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89);
v___x_217_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__90, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__90_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__90);
v___x_218_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_218_, 0, v___x_217_);
lean_ctor_set(v___x_218_, 1, v___x_216_);
return v___x_218_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__92(void){
_start:
{
lean_object* v___x_219_; lean_object* v___x_220_; lean_object* v___x_221_; lean_object* v___x_222_; 
v___x_219_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__91, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__91_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__91);
v___x_220_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__88));
v___x_221_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__86));
v___x_222_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_222_, 0, v___x_221_);
lean_ctor_set(v___x_222_, 1, v___x_220_);
lean_ctor_set(v___x_222_, 2, v___x_219_);
return v___x_222_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94(void){
_start:
{
lean_object* v___x_224_; lean_object* v___x_225_; 
v___x_224_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_225_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_225_, 0, v___x_224_);
return v___x_225_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__95(void){
_start:
{
lean_object* v___x_226_; lean_object* v___x_227_; 
v___x_226_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_227_ = l_Rat_neg(v___x_226_);
return v___x_227_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96(void){
_start:
{
lean_object* v___x_228_; lean_object* v___x_229_; 
v___x_228_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__95, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__95_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__95);
v___x_229_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_229_, 0, v___x_228_);
return v___x_229_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__100(void){
_start:
{
lean_object* v___x_237_; lean_object* v___x_238_; lean_object* v___x_239_; 
v___x_237_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__99));
v___x_238_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96);
v___x_239_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_239_, 0, v___x_238_);
lean_ctor_set(v___x_239_, 1, v___x_237_);
return v___x_239_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__101(void){
_start:
{
lean_object* v___x_240_; lean_object* v___x_241_; lean_object* v___x_242_; 
v___x_240_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__97));
v___x_241_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__100, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__100_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__100);
v___x_242_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_242_, 0, v___x_241_);
lean_ctor_set(v___x_242_, 1, v___x_240_);
return v___x_242_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102(void){
_start:
{
lean_object* v___x_243_; lean_object* v___x_244_; lean_object* v___x_245_; 
v___x_243_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__101, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__101_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__101);
v___x_244_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94);
v___x_245_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_245_, 0, v___x_244_);
lean_ctor_set(v___x_245_, 1, v___x_243_);
return v___x_245_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105(void){
_start:
{
lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; 
v___x_250_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__104));
v___x_251_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_252_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_252_, 0, v___x_251_);
lean_ctor_set(v___x_252_, 1, v___x_250_);
return v___x_252_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__106(void){
_start:
{
lean_object* v___x_253_; lean_object* v___x_254_; 
v___x_253_ = lean_unsigned_to_nat(249999u);
v___x_254_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_253_);
return v___x_254_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__107(void){
_start:
{
lean_object* v___x_255_; lean_object* v___x_256_; 
v___x_255_ = lean_unsigned_to_nat(1000000u);
v___x_256_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_255_);
return v___x_256_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__108(void){
_start:
{
lean_object* v___x_257_; lean_object* v___x_258_; lean_object* v___x_259_; 
v___x_257_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__107, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__107_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__107);
v___x_258_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__106, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__106_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__106);
v___x_259_ = l_Rat_div(v___x_258_, v___x_257_);
return v___x_259_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109(void){
_start:
{
lean_object* v___x_260_; lean_object* v___x_261_; lean_object* v___x_262_; 
v___x_260_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89);
v___x_261_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__108, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__108_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__108);
v___x_262_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_262_, 0, v___x_261_);
lean_ctor_set(v___x_262_, 1, v___x_260_);
return v___x_262_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__110(void){
_start:
{
lean_object* v___x_263_; lean_object* v___x_264_; lean_object* v___x_265_; lean_object* v___x_266_; 
v___x_263_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109);
v___x_264_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105);
v___x_265_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__93));
v___x_266_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_266_, 0, v___x_265_);
lean_ctor_set(v___x_266_, 1, v___x_264_);
lean_ctor_set(v___x_266_, 2, v___x_263_);
return v___x_266_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__114(void){
_start:
{
lean_object* v___x_272_; lean_object* v___x_273_; lean_object* v___x_274_; 
v___x_272_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__113));
v___x_273_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105);
v___x_274_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_274_, 0, v___x_273_);
lean_ctor_set(v___x_274_, 1, v___x_272_);
return v___x_274_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__115(void){
_start:
{
lean_object* v___x_275_; lean_object* v___x_276_; 
v___x_275_ = lean_unsigned_to_nat(624999u);
v___x_276_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_275_);
return v___x_276_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__116(void){
_start:
{
lean_object* v___x_277_; lean_object* v___x_278_; 
v___x_277_ = lean_unsigned_to_nat(10000000u);
v___x_278_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_277_);
return v___x_278_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__117(void){
_start:
{
lean_object* v___x_279_; lean_object* v___x_280_; lean_object* v___x_281_; 
v___x_279_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__116, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__116_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__116);
v___x_280_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__115, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__115_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__115);
v___x_281_ = l_Rat_div(v___x_280_, v___x_279_);
return v___x_281_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118(void){
_start:
{
lean_object* v___x_282_; lean_object* v___x_283_; 
v___x_282_ = lean_unsigned_to_nat(16u);
v___x_283_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_282_);
return v___x_283_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119(void){
_start:
{
lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v___x_286_; 
v___x_284_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118);
v___x_285_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__117, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__117_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__117);
v___x_286_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_286_, 0, v___x_285_);
lean_ctor_set(v___x_286_, 1, v___x_284_);
return v___x_286_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__120(void){
_start:
{
lean_object* v___x_287_; lean_object* v___x_288_; lean_object* v___x_289_; lean_object* v___x_290_; 
v___x_287_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119);
v___x_288_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__114, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__114_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__114);
v___x_289_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__111));
v___x_290_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_290_, 0, v___x_289_);
lean_ctor_set(v___x_290_, 1, v___x_288_);
lean_ctor_set(v___x_290_, 2, v___x_287_);
return v___x_290_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__124(void){
_start:
{
lean_object* v___x_296_; lean_object* v___x_297_; lean_object* v___x_298_; 
v___x_296_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__123));
v___x_297_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105);
v___x_298_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_298_, 0, v___x_297_);
lean_ctor_set(v___x_298_, 1, v___x_296_);
return v___x_298_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__125(void){
_start:
{
lean_object* v___x_299_; lean_object* v___x_300_; lean_object* v___x_301_; lean_object* v___x_302_; 
v___x_299_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119);
v___x_300_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__124, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__124_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__124);
v___x_301_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__121));
v___x_302_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_302_, 0, v___x_301_);
lean_ctor_set(v___x_302_, 1, v___x_300_);
lean_ctor_set(v___x_302_, 2, v___x_299_);
return v___x_302_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136(void){
_start:
{
lean_object* v___x_326_; lean_object* v___x_327_; 
v___x_326_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46);
v___x_327_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_327_, 0, v___x_326_);
return v___x_327_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__137(void){
_start:
{
lean_object* v___x_328_; lean_object* v___x_329_; lean_object* v___x_330_; 
v___x_328_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__127));
v___x_329_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136);
v___x_330_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_330_, 0, v___x_329_);
lean_ctor_set(v___x_330_, 1, v___x_328_);
return v___x_330_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__140(void){
_start:
{
lean_object* v___x_335_; lean_object* v___x_336_; lean_object* v___x_337_; 
v___x_335_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139));
v___x_336_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__137, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__137_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__137);
v___x_337_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_337_, 0, v___x_336_);
lean_ctor_set(v___x_337_, 1, v___x_335_);
return v___x_337_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__143(void){
_start:
{
lean_object* v___x_342_; lean_object* v___x_343_; lean_object* v___x_344_; 
v___x_342_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__142));
v___x_343_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__140, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__140_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__140);
v___x_344_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_344_, 0, v___x_343_);
lean_ctor_set(v___x_344_, 1, v___x_342_);
return v___x_344_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__146(void){
_start:
{
lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; 
v___x_349_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__145));
v___x_350_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__143, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__143_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__143);
v___x_351_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_351_, 0, v___x_350_);
lean_ctor_set(v___x_351_, 1, v___x_349_);
return v___x_351_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__147(void){
_start:
{
lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; 
v___x_352_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__146, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__146_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__146);
v___x_353_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__135));
v___x_354_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_354_, 0, v___x_353_);
lean_ctor_set(v___x_354_, 1, v___x_352_);
return v___x_354_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__150(void){
_start:
{
lean_object* v___x_361_; lean_object* v___x_362_; lean_object* v___x_363_; 
v___x_361_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__149));
v___x_362_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__147, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__147_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__147);
v___x_363_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_363_, 0, v___x_362_);
lean_ctor_set(v___x_363_, 1, v___x_361_);
return v___x_363_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__151(void){
_start:
{
lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; 
v___x_364_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139));
v___x_365_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136);
v___x_366_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_366_, 0, v___x_365_);
lean_ctor_set(v___x_366_, 1, v___x_364_);
return v___x_366_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__152(void){
_start:
{
lean_object* v___x_367_; lean_object* v___x_368_; lean_object* v___x_369_; 
v___x_367_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__142));
v___x_368_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__151, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__151_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__151);
v___x_369_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_369_, 0, v___x_368_);
lean_ctor_set(v___x_369_, 1, v___x_367_);
return v___x_369_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__153(void){
_start:
{
lean_object* v___x_370_; lean_object* v___x_371_; lean_object* v___x_372_; 
v___x_370_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__145));
v___x_371_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__152, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__152_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__152);
v___x_372_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_372_, 0, v___x_371_);
lean_ctor_set(v___x_372_, 1, v___x_370_);
return v___x_372_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__154(void){
_start:
{
lean_object* v___x_373_; lean_object* v___x_374_; lean_object* v___x_375_; 
v___x_373_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__153, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__153_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__153);
v___x_374_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__150, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__150_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__150);
v___x_375_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_375_, 0, v___x_374_);
lean_ctor_set(v___x_375_, 1, v___x_373_);
return v___x_375_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155(void){
_start:
{
lean_object* v___x_376_; lean_object* v___x_377_; lean_object* v___x_378_; 
v___x_376_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__97));
v___x_377_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__154, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__154_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__154);
v___x_378_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_378_, 0, v___x_377_);
lean_ctor_set(v___x_378_, 1, v___x_376_);
return v___x_378_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__156(void){
_start:
{
lean_object* v___x_379_; lean_object* v___x_380_; 
v___x_379_ = lean_unsigned_to_nat(544862367u);
v___x_380_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_379_);
return v___x_380_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157(void){
_start:
{
lean_object* v___x_381_; lean_object* v___x_382_; 
v___x_381_ = lean_unsigned_to_nat(1000000000u);
v___x_382_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_381_);
return v___x_382_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__158(void){
_start:
{
lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; 
v___x_383_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157);
v___x_384_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__156, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__156_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__156);
v___x_385_ = l_Rat_div(v___x_384_, v___x_383_);
return v___x_385_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__159(void){
_start:
{
lean_object* v___x_386_; lean_object* v___x_387_; 
v___x_386_ = lean_unsigned_to_nat(313694119u);
v___x_387_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_386_);
return v___x_387_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__160(void){
_start:
{
lean_object* v___x_388_; lean_object* v___x_389_; lean_object* v___x_390_; 
v___x_388_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__107, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__107_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__107);
v___x_389_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__159, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__159_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__159);
v___x_390_ = l_Rat_div(v___x_389_, v___x_388_);
return v___x_390_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__161(void){
_start:
{
lean_object* v___x_391_; lean_object* v___x_392_; lean_object* v___x_393_; 
v___x_391_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__160, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__160_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__160);
v___x_392_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__158, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__158_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__158);
v___x_393_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_393_, 0, v___x_392_);
lean_ctor_set(v___x_393_, 1, v___x_391_);
return v___x_393_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162(void){
_start:
{
lean_object* v___x_394_; lean_object* v___x_395_; lean_object* v___x_396_; lean_object* v___x_397_; 
v___x_394_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__161, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__161_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__161);
v___x_395_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155);
v___x_396_ = lean_box(0);
v___x_397_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_397_, 0, v___x_396_);
lean_ctor_set(v___x_397_, 1, v___x_395_);
lean_ctor_set(v___x_397_, 2, v___x_394_);
return v___x_397_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__163(void){
_start:
{
lean_object* v___x_398_; lean_object* v___x_399_; 
v___x_398_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162);
v___x_399_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_399_, 0, v___x_398_);
return v___x_399_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164(void){
_start:
{
lean_object* v___x_400_; lean_object* v___x_401_; 
v___x_400_ = lean_unsigned_to_nat(13u);
v___x_401_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_400_);
return v___x_401_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__165(void){
_start:
{
lean_object* v___x_402_; lean_object* v___x_403_; 
v___x_402_ = lean_cstr_to_nat("4294967296");
v___x_403_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_402_);
return v___x_403_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__166(void){
_start:
{
lean_object* v___x_404_; lean_object* v___x_405_; lean_object* v___x_406_; 
v___x_404_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__165, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__165_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__165);
v___x_405_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164);
v___x_406_ = l_Rat_div(v___x_405_, v___x_404_);
return v___x_406_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__167(void){
_start:
{
lean_object* v___x_407_; lean_object* v___x_408_; 
v___x_407_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__166, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__166_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__166);
v___x_408_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_408_, 0, v___x_407_);
return v___x_408_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__168(void){
_start:
{
lean_object* v___x_409_; lean_object* v___x_410_; 
v___x_409_ = lean_unsigned_to_nat(550163463u);
v___x_410_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_409_);
return v___x_410_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__169(void){
_start:
{
lean_object* v___x_411_; lean_object* v___x_412_; 
v___x_411_ = lean_cstr_to_nat("10000000000000");
v___x_412_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_411_);
return v___x_412_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__170(void){
_start:
{
lean_object* v___x_413_; lean_object* v___x_414_; lean_object* v___x_415_; 
v___x_413_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__169, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__169_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__169);
v___x_414_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__168, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__168_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__168);
v___x_415_ = l_Rat_div(v___x_414_, v___x_413_);
return v___x_415_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__171(void){
_start:
{
lean_object* v___x_416_; lean_object* v___x_417_; 
v___x_416_ = lean_unsigned_to_nat(68770433u);
v___x_417_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_416_);
return v___x_417_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__172(void){
_start:
{
lean_object* v___x_418_; lean_object* v___x_419_; 
v___x_418_ = lean_cstr_to_nat("1250000000000");
v___x_419_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_418_);
return v___x_419_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__173(void){
_start:
{
lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; 
v___x_420_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__172, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__172_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__172);
v___x_421_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__171, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__171_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__171);
v___x_422_ = l_Rat_div(v___x_421_, v___x_420_);
return v___x_422_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__174(void){
_start:
{
lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; 
v___x_423_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__173, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__173_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__173);
v___x_424_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__170, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__170_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__170);
v___x_425_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_425_, 0, v___x_424_);
lean_ctor_set(v___x_425_, 1, v___x_423_);
return v___x_425_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175(void){
_start:
{
lean_object* v___x_426_; lean_object* v___x_427_; lean_object* v___x_428_; lean_object* v___x_429_; 
v___x_426_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__174, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__174_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__174);
v___x_427_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__167, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__167_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__167);
v___x_428_ = lean_box(0);
v___x_429_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_429_, 0, v___x_428_);
lean_ctor_set(v___x_429_, 1, v___x_427_);
lean_ctor_set(v___x_429_, 2, v___x_426_);
return v___x_429_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__176(void){
_start:
{
lean_object* v___x_430_; lean_object* v___x_431_; lean_object* v___x_432_; 
v___x_430_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175);
v___x_431_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__100, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__100_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__100);
v___x_432_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_432_, 0, v___x_431_);
lean_ctor_set(v___x_432_, 1, v___x_430_);
return v___x_432_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__177(void){
_start:
{
lean_object* v___x_433_; lean_object* v___x_434_; lean_object* v___x_435_; 
v___x_433_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__138));
v___x_434_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__176);
v___x_435_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_435_, 0, v___x_434_);
lean_ctor_set(v___x_435_, 1, v___x_433_);
return v___x_435_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__178(void){
_start:
{
lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; 
v___x_436_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__141));
v___x_437_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__177, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__177_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__177);
v___x_438_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_438_, 0, v___x_437_);
lean_ctor_set(v___x_438_, 1, v___x_436_);
return v___x_438_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__179(void){
_start:
{
lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; 
v___x_439_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__144));
v___x_440_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__178, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__178_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__178);
v___x_441_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_441_, 0, v___x_440_);
lean_ctor_set(v___x_441_, 1, v___x_439_);
return v___x_441_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180(void){
_start:
{
lean_object* v___x_442_; lean_object* v___x_443_; lean_object* v___x_444_; 
v___x_442_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__179, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__179_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__179);
v___x_443_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__163, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__163_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__163);
v___x_444_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_444_, 0, v___x_443_);
lean_ctor_set(v___x_444_, 1, v___x_442_);
return v___x_444_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__181(void){
_start:
{
lean_object* v___x_445_; lean_object* v___x_446_; 
v___x_445_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180);
v___x_446_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_446_, 0, v___x_445_);
lean_ctor_set(v___x_446_, 1, v___x_445_);
return v___x_446_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__182(void){
_start:
{
lean_object* v___x_447_; lean_object* v___x_448_; lean_object* v___x_449_; 
v___x_447_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_448_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__181);
v___x_449_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_449_, 0, v___x_448_);
lean_ctor_set(v___x_449_, 1, v___x_447_);
return v___x_449_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__183(void){
_start:
{
lean_object* v___x_450_; lean_object* v___x_451_; 
v___x_450_ = lean_unsigned_to_nat(200000001u);
v___x_451_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_450_);
return v___x_451_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__184(void){
_start:
{
lean_object* v___x_452_; lean_object* v___x_453_; lean_object* v___x_454_; 
v___x_452_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57);
v___x_453_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__183, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__183_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__183);
v___x_454_ = l_Rat_div(v___x_453_, v___x_452_);
return v___x_454_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__185(void){
_start:
{
lean_object* v___x_455_; lean_object* v___x_456_; lean_object* v___x_457_; 
v___x_455_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__184, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__184_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__184);
v___x_456_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__46);
v___x_457_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_457_, 0, v___x_456_);
lean_ctor_set(v___x_457_, 1, v___x_455_);
return v___x_457_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__186(void){
_start:
{
lean_object* v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; 
v___x_458_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__185, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__185_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__185);
v___x_459_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98));
v___x_460_ = lean_box(0);
v___x_461_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_461_, 0, v___x_460_);
lean_ctor_set(v___x_461_, 1, v___x_459_);
lean_ctor_set(v___x_461_, 2, v___x_458_);
return v___x_461_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__187(void){
_start:
{
lean_object* v___x_462_; lean_object* v___x_463_; 
v___x_462_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__186, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__186_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__186);
v___x_463_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_463_, 0, v___x_462_);
return v___x_463_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__188(void){
_start:
{
lean_object* v___x_464_; lean_object* v___x_465_; lean_object* v___x_466_; 
v___x_464_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175);
v___x_465_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__187, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__187_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__187);
v___x_466_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_466_, 0, v___x_465_);
lean_ctor_set(v___x_466_, 1, v___x_464_);
return v___x_466_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__189(void){
_start:
{
lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___x_469_; 
v___x_467_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__138));
v___x_468_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__188, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__188_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__188);
v___x_469_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_469_, 0, v___x_468_);
lean_ctor_set(v___x_469_, 1, v___x_467_);
return v___x_469_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__190(void){
_start:
{
lean_object* v___x_470_; lean_object* v___x_471_; lean_object* v___x_472_; 
v___x_470_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__141));
v___x_471_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__189, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__189_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__189);
v___x_472_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_472_, 0, v___x_471_);
lean_ctor_set(v___x_472_, 1, v___x_470_);
return v___x_472_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__191(void){
_start:
{
lean_object* v___x_473_; lean_object* v___x_474_; lean_object* v___x_475_; 
v___x_473_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__144));
v___x_474_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__190, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__190_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__190);
v___x_475_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_475_, 0, v___x_474_);
lean_ctor_set(v___x_475_, 1, v___x_473_);
return v___x_475_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__192(void){
_start:
{
lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; 
v___x_476_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__191, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__191_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__191);
v___x_477_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94);
v___x_478_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_478_, 0, v___x_477_);
lean_ctor_set(v___x_478_, 1, v___x_476_);
return v___x_478_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__193(void){
_start:
{
lean_object* v___x_479_; lean_object* v___x_480_; 
v___x_479_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__192, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__192_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__192);
v___x_480_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_480_, 0, v___x_479_);
lean_ctor_set(v___x_480_, 1, v___x_479_);
return v___x_480_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__194(void){
_start:
{
lean_object* v___x_481_; lean_object* v___x_482_; 
v___x_481_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__193, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__193_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__193);
v___x_482_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_482_, 0, v___x_481_);
return v___x_482_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__195(void){
_start:
{
lean_object* v___x_483_; lean_object* v___x_484_; lean_object* v___x_485_; 
v___x_483_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__194, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__194_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__194);
v___x_484_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__182, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__182_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__182);
v___x_485_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_485_, 0, v___x_484_);
lean_ctor_set(v___x_485_, 1, v___x_483_);
return v___x_485_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196(void){
_start:
{
lean_object* v___x_486_; lean_object* v___x_487_; 
v___x_486_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__90, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__90_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__90);
v___x_487_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_487_, 0, v___x_486_);
return v___x_487_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__198(void){
_start:
{
lean_object* v___x_490_; lean_object* v___x_491_; 
v___x_490_ = lean_unsigned_to_nat(256u);
v___x_491_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_490_);
return v___x_491_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199(void){
_start:
{
lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; 
v___x_492_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__198, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__198_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__198);
v___x_493_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_494_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_494_, 0, v___x_493_);
lean_ctor_set(v___x_494_, 1, v___x_492_);
return v___x_494_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200(void){
_start:
{
lean_object* v___x_495_; lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; 
v___x_495_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199);
v___x_496_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197));
v___x_497_ = lean_box(0);
v___x_498_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_498_, 0, v___x_497_);
lean_ctor_set(v___x_498_, 1, v___x_496_);
lean_ctor_set(v___x_498_, 2, v___x_495_);
return v___x_498_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201(void){
_start:
{
lean_object* v___x_499_; lean_object* v___x_500_; 
v___x_499_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200);
v___x_500_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_500_, 0, v___x_499_);
return v___x_500_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__202(void){
_start:
{
lean_object* v___x_501_; lean_object* v___x_502_; lean_object* v___x_503_; 
v___x_501_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201);
v___x_502_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196);
v___x_503_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_503_, 0, v___x_502_);
lean_ctor_set(v___x_503_, 1, v___x_501_);
return v___x_503_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__203(void){
_start:
{
lean_object* v___x_504_; lean_object* v___x_505_; 
v___x_504_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180);
v___x_505_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_505_, 0, v___x_504_);
return v___x_505_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__204(void){
_start:
{
lean_object* v___x_506_; lean_object* v___x_507_; lean_object* v___x_508_; 
v___x_506_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__203, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__203_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__203);
v___x_507_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196);
v___x_508_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_508_, 0, v___x_507_);
lean_ctor_set(v___x_508_, 1, v___x_506_);
return v___x_508_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__205(void){
_start:
{
lean_object* v___x_509_; lean_object* v___x_510_; 
v___x_509_ = lean_unsigned_to_nat(99999999u);
v___x_510_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_509_);
return v___x_510_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__206(void){
_start:
{
lean_object* v___x_511_; lean_object* v___x_512_; lean_object* v___x_513_; 
v___x_511_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57);
v___x_512_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__205, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__205_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__205);
v___x_513_ = l_Rat_div(v___x_512_, v___x_511_);
return v___x_513_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__207(void){
_start:
{
lean_object* v___x_514_; lean_object* v___x_515_; lean_object* v___x_516_; 
v___x_514_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_515_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__206, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__206_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__206);
v___x_516_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_516_, 0, v___x_515_);
lean_ctor_set(v___x_516_, 1, v___x_514_);
return v___x_516_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__208(void){
_start:
{
lean_object* v___x_517_; lean_object* v___x_518_; lean_object* v___x_519_; lean_object* v___x_520_; 
v___x_517_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__207, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__207_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__207);
v___x_518_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_519_ = lean_box(0);
v___x_520_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_520_, 0, v___x_519_);
lean_ctor_set(v___x_520_, 1, v___x_518_);
lean_ctor_set(v___x_520_, 2, v___x_517_);
return v___x_520_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209(void){
_start:
{
lean_object* v___x_521_; lean_object* v___x_522_; 
v___x_521_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__208, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__208_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__208);
v___x_522_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_522_, 0, v___x_521_);
return v___x_522_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__210(void){
_start:
{
lean_object* v___x_523_; lean_object* v___x_524_; lean_object* v___x_525_; 
v___x_523_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209);
v___x_524_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__204, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__204_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__204);
v___x_525_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_525_, 0, v___x_524_);
lean_ctor_set(v___x_525_, 1, v___x_523_);
return v___x_525_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214(void){
_start:
{
lean_object* v___x_532_; lean_object* v___x_533_; lean_object* v___x_534_; 
v___x_532_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__213));
v___x_533_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94);
v___x_534_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_534_, 0, v___x_533_);
lean_ctor_set(v___x_534_, 1, v___x_532_);
return v___x_534_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__215(void){
_start:
{
lean_object* v___x_535_; lean_object* v___x_536_; 
v___x_535_ = lean_unsigned_to_nat(707106781u);
v___x_536_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_535_);
return v___x_536_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__216(void){
_start:
{
lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; 
v___x_537_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157);
v___x_538_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__215, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__215_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__215);
v___x_539_ = l_Rat_div(v___x_538_, v___x_537_);
return v___x_539_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__217(void){
_start:
{
lean_object* v___x_540_; lean_object* v___x_541_; 
v___x_540_ = lean_unsigned_to_nat(999992371u);
v___x_541_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_540_);
return v___x_541_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__218(void){
_start:
{
lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_544_; 
v___x_542_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__157);
v___x_543_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__217, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__217_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__217);
v___x_544_ = l_Rat_div(v___x_543_, v___x_542_);
return v___x_544_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__219(void){
_start:
{
lean_object* v___x_545_; lean_object* v___x_546_; lean_object* v___x_547_; 
v___x_545_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__218, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__218_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__218);
v___x_546_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__216, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__216_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__216);
v___x_547_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_547_, 0, v___x_546_);
lean_ctor_set(v___x_547_, 1, v___x_545_);
return v___x_547_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220(void){
_start:
{
lean_object* v___x_548_; lean_object* v___x_549_; lean_object* v___x_550_; lean_object* v___x_551_; 
v___x_548_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__219, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__219_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__219);
v___x_549_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214);
v___x_550_ = lean_box(0);
v___x_551_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_551_, 0, v___x_550_);
lean_ctor_set(v___x_551_, 1, v___x_549_);
lean_ctor_set(v___x_551_, 2, v___x_548_);
return v___x_551_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221(void){
_start:
{
lean_object* v___x_552_; lean_object* v___x_553_; 
v___x_552_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220);
v___x_553_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_553_, 0, v___x_552_);
return v___x_553_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__222(void){
_start:
{
lean_object* v___x_554_; lean_object* v___x_555_; lean_object* v___x_556_; 
v___x_554_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221);
v___x_555_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__210, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__210_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__210);
v___x_556_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_556_, 0, v___x_555_);
lean_ctor_set(v___x_556_, 1, v___x_554_);
return v___x_556_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__223(void){
_start:
{
lean_object* v___x_557_; lean_object* v___x_558_; lean_object* v___x_559_; 
v___x_557_ = lean_box(6);
v___x_558_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__222, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__222_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__222);
v___x_559_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_559_, 0, v___x_558_);
lean_ctor_set(v___x_559_, 1, v___x_557_);
return v___x_559_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__225(void){
_start:
{
lean_object* v___x_562_; lean_object* v___x_563_; lean_object* v___x_564_; 
v___x_562_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224));
v___x_563_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__223, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__223_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__223);
v___x_564_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_564_, 0, v___x_563_);
lean_ctor_set(v___x_564_, 1, v___x_562_);
return v___x_564_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__227(void){
_start:
{
lean_object* v___x_567_; lean_object* v___x_568_; lean_object* v___x_569_; 
v___x_567_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__226));
v___x_568_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__225, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__225_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__225);
v___x_569_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_569_, 0, v___x_568_);
lean_ctor_set(v___x_569_, 1, v___x_567_);
return v___x_569_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__230(void){
_start:
{
lean_object* v___x_574_; lean_object* v___x_575_; lean_object* v___x_576_; 
v___x_574_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__229));
v___x_575_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__227, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__227_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__227);
v___x_576_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_576_, 0, v___x_575_);
lean_ctor_set(v___x_576_, 1, v___x_574_);
return v___x_576_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__232(void){
_start:
{
lean_object* v___x_579_; lean_object* v___x_580_; lean_object* v___x_581_; lean_object* v___x_582_; 
v___x_579_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199);
v___x_580_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__231));
v___x_581_ = lean_box(0);
v___x_582_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_582_, 0, v___x_581_);
lean_ctor_set(v___x_582_, 1, v___x_580_);
lean_ctor_set(v___x_582_, 2, v___x_579_);
return v___x_582_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__233(void){
_start:
{
lean_object* v___x_583_; lean_object* v___x_584_; lean_object* v___x_585_; 
v___x_583_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__232, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__232_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__232);
v___x_584_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__230, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__230_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__230);
v___x_585_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_585_, 0, v___x_584_);
lean_ctor_set(v___x_585_, 1, v___x_583_);
return v___x_585_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__235(void){
_start:
{
lean_object* v___x_588_; lean_object* v___x_589_; lean_object* v___x_590_; 
v___x_588_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__234));
v___x_589_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__233, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__233_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__233);
v___x_590_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_590_, 0, v___x_589_);
lean_ctor_set(v___x_590_, 1, v___x_588_);
return v___x_590_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__238(void){
_start:
{
lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; 
v___x_595_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237));
v___x_596_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__235, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__235_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__235);
v___x_597_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_597_, 0, v___x_596_);
lean_ctor_set(v___x_597_, 1, v___x_595_);
return v___x_597_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__239(void){
_start:
{
lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; 
v___x_598_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__238, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__238_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__238);
v___x_599_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__202, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__202_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__202);
v___x_600_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_600_, 0, v___x_599_);
lean_ctor_set(v___x_600_, 1, v___x_598_);
return v___x_600_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__240(void){
_start:
{
lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; 
v___x_601_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201);
v___x_602_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__239, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__239_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__239);
v___x_603_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_603_, 0, v___x_602_);
lean_ctor_set(v___x_603_, 1, v___x_601_);
return v___x_603_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__241(void){
_start:
{
lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; 
v___x_604_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118);
v___x_605_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_606_ = l_Rat_div(v___x_605_, v___x_604_);
return v___x_606_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242(void){
_start:
{
lean_object* v___x_607_; lean_object* v___x_608_; 
v___x_607_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__241, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__241_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__241);
v___x_608_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_608_, 0, v___x_607_);
return v___x_608_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__243(void){
_start:
{
lean_object* v___x_609_; lean_object* v___x_610_; 
v___x_609_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__181);
v___x_610_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_610_, 0, v___x_609_);
return v___x_610_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__244(void){
_start:
{
lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; 
v___x_611_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__243, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__243_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__243);
v___x_612_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242);
v___x_613_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_613_, 0, v___x_612_);
lean_ctor_set(v___x_613_, 1, v___x_611_);
return v___x_613_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245(void){
_start:
{
lean_object* v___x_614_; lean_object* v___x_615_; 
v___x_614_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_615_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_615_, 0, v___x_614_);
return v___x_615_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__246(void){
_start:
{
lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; 
v___x_616_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245);
v___x_617_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__244, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__244_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__244);
v___x_618_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_618_, 0, v___x_617_);
lean_ctor_set(v___x_618_, 1, v___x_616_);
return v___x_618_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247(void){
_start:
{
lean_object* v___x_619_; lean_object* v___x_620_; 
v___x_619_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214);
v___x_620_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_620_, 0, v___x_619_);
return v___x_620_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__248(void){
_start:
{
lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; 
v___x_621_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247);
v___x_622_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__246, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__246_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__246);
v___x_623_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_623_, 0, v___x_622_);
lean_ctor_set(v___x_623_, 1, v___x_621_);
return v___x_623_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__250(void){
_start:
{
lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; 
v___x_626_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249));
v___x_627_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__248, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__248_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__248);
v___x_628_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_628_, 0, v___x_627_);
lean_ctor_set(v___x_628_, 1, v___x_626_);
return v___x_628_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__252(void){
_start:
{
lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; 
v___x_631_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251));
v___x_632_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__250, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__250_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__250);
v___x_633_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_633_, 0, v___x_632_);
lean_ctor_set(v___x_633_, 1, v___x_631_);
return v___x_633_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__254(void){
_start:
{
lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; 
v___x_636_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__253));
v___x_637_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__252, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__252_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__252);
v___x_638_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_638_, 0, v___x_637_);
lean_ctor_set(v___x_638_, 1, v___x_636_);
return v___x_638_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__257(void){
_start:
{
lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; 
v___x_643_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__256));
v___x_644_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__254, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__254_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__254);
v___x_645_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_645_, 0, v___x_644_);
lean_ctor_set(v___x_645_, 1, v___x_643_);
return v___x_645_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__258(void){
_start:
{
lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; 
v___x_646_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__231));
v___x_647_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__257, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__257_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__257);
v___x_648_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_648_, 0, v___x_647_);
lean_ctor_set(v___x_648_, 1, v___x_646_);
return v___x_648_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__260(void){
_start:
{
lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; 
v___x_651_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__259));
v___x_652_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__258, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__258_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__258);
v___x_653_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_653_, 0, v___x_652_);
lean_ctor_set(v___x_653_, 1, v___x_651_);
return v___x_653_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__263(void){
_start:
{
lean_object* v___x_658_; lean_object* v___x_659_; lean_object* v___x_660_; 
v___x_658_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__262));
v___x_659_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__260, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__260_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__260);
v___x_660_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_660_, 0, v___x_659_);
lean_ctor_set(v___x_660_, 1, v___x_658_);
return v___x_660_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__264(void){
_start:
{
lean_object* v___x_661_; lean_object* v___x_662_; lean_object* v___x_663_; 
v___x_661_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__263, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__263_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__263);
v___x_662_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__240, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__240_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__240);
v___x_663_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_663_, 0, v___x_662_);
lean_ctor_set(v___x_663_, 1, v___x_661_);
return v___x_663_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__265(void){
_start:
{
lean_object* v___x_664_; lean_object* v___x_665_; 
v___x_664_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__264, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__264_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__264);
v___x_665_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_665_, 0, v___x_664_);
return v___x_665_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__266(void){
_start:
{
lean_object* v___x_666_; lean_object* v___x_667_; lean_object* v___x_668_; 
v___x_666_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__265, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__265_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__265);
v___x_667_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__195, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__195_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__195);
v___x_668_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_668_, 0, v___x_667_);
lean_ctor_set(v___x_668_, 1, v___x_666_);
return v___x_668_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__267(void){
_start:
{
lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; 
v___x_669_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98));
v___x_670_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__266, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__266_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__266);
v___x_671_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_671_, 0, v___x_670_);
lean_ctor_set(v___x_671_, 1, v___x_669_);
return v___x_671_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__269(void){
_start:
{
lean_object* v___x_674_; lean_object* v___x_675_; lean_object* v___x_676_; 
v___x_674_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268));
v___x_675_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__267, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__267_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__267);
v___x_676_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_676_, 0, v___x_675_);
lean_ctor_set(v___x_676_, 1, v___x_674_);
return v___x_676_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__272(void){
_start:
{
lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; 
v___x_681_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271));
v___x_682_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__269, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__269_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__269);
v___x_683_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_683_, 0, v___x_682_);
lean_ctor_set(v___x_683_, 1, v___x_681_);
return v___x_683_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__273(void){
_start:
{
lean_object* v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; 
v___x_684_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__104));
v___x_685_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__272, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__272_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__272);
v___x_686_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_686_, 0, v___x_685_);
lean_ctor_set(v___x_686_, 1, v___x_684_);
return v___x_686_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__275(void){
_start:
{
lean_object* v___x_689_; lean_object* v___x_690_; lean_object* v___x_691_; 
v___x_689_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__274));
v___x_690_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__273, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__273_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__273);
v___x_691_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_691_, 0, v___x_690_);
lean_ctor_set(v___x_691_, 1, v___x_689_);
return v___x_691_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__276(void){
_start:
{
lean_object* v___x_692_; lean_object* v___x_693_; lean_object* v___x_694_; 
v___x_692_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197));
v___x_693_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__275, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__275_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__275);
v___x_694_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_694_, 0, v___x_693_);
lean_ctor_set(v___x_694_, 1, v___x_692_);
return v___x_694_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__277(void){
_start:
{
lean_object* v___x_695_; lean_object* v___x_696_; 
v___x_695_ = lean_unsigned_to_nat(138923u);
v___x_696_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_695_);
return v___x_696_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__278(void){
_start:
{
lean_object* v___x_697_; 
v___x_697_ = lean_cstr_to_nat("20000000000000000000000000");
return v___x_697_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__279(void){
_start:
{
lean_object* v___x_698_; lean_object* v___x_699_; 
v___x_698_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__278, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__278_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__278);
v___x_699_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_698_);
return v___x_699_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__280(void){
_start:
{
lean_object* v___x_700_; lean_object* v___x_701_; lean_object* v___x_702_; 
v___x_700_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__279, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__279_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__279);
v___x_701_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__277, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__277_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__277);
v___x_702_ = l_Rat_div(v___x_701_, v___x_700_);
return v___x_702_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__281(void){
_start:
{
lean_object* v___x_703_; lean_object* v___x_704_; 
v___x_703_ = lean_cstr_to_nat("9381300000000");
v___x_704_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_703_);
return v___x_704_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__282(void){
_start:
{
lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; 
v___x_705_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__281, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__281_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__281);
v___x_706_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__280, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__280_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__280);
v___x_707_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_707_, 0, v___x_706_);
lean_ctor_set(v___x_707_, 1, v___x_705_);
return v___x_707_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__283(void){
_start:
{
lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; lean_object* v___x_711_; 
v___x_708_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__282, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__282_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__282);
v___x_709_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__276, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__276_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__276);
v___x_710_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__126));
v___x_711_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_711_, 0, v___x_710_);
lean_ctor_set(v___x_711_, 1, v___x_709_);
lean_ctor_set(v___x_711_, 2, v___x_708_);
return v___x_711_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__285(void){
_start:
{
lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; 
v___x_713_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220);
v___x_714_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__180);
v___x_715_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_715_, 0, v___x_714_);
lean_ctor_set(v___x_715_, 1, v___x_713_);
return v___x_715_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__286(void){
_start:
{
lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; 
v___x_716_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__228));
v___x_717_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__285, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__285_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__285);
v___x_718_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_718_, 0, v___x_717_);
lean_ctor_set(v___x_718_, 1, v___x_716_);
return v___x_718_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__287(void){
_start:
{
lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; 
v___x_719_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201);
v___x_720_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__286, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__286_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__286);
v___x_721_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_721_, 0, v___x_720_);
lean_ctor_set(v___x_721_, 1, v___x_719_);
return v___x_721_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__288(void){
_start:
{
lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v___x_724_; 
v___x_722_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__236));
v___x_723_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__287, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__287_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__287);
v___x_724_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_724_, 0, v___x_723_);
lean_ctor_set(v___x_724_, 1, v___x_722_);
return v___x_724_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__289(void){
_start:
{
lean_object* v___x_725_; lean_object* v___x_726_; 
v___x_725_ = lean_unsigned_to_nat(246399u);
v___x_726_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_725_);
return v___x_726_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__290(void){
_start:
{
lean_object* v___x_727_; lean_object* v___x_728_; 
v___x_727_ = lean_cstr_to_nat("250000000000");
v___x_728_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_727_);
return v___x_728_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__291(void){
_start:
{
lean_object* v___x_729_; lean_object* v___x_730_; lean_object* v___x_731_; 
v___x_729_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__290, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__290_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__290);
v___x_730_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__289, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__289_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__289);
v___x_731_ = l_Rat_div(v___x_730_, v___x_729_);
return v___x_731_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__292(void){
_start:
{
lean_object* v___x_732_; lean_object* v___x_733_; 
v___x_732_ = lean_unsigned_to_nat(5873u);
v___x_733_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_732_);
return v___x_733_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__293(void){
_start:
{
lean_object* v___x_734_; lean_object* v___x_735_; 
v___x_734_ = lean_unsigned_to_nat(800u);
v___x_735_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_734_);
return v___x_735_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__294(void){
_start:
{
lean_object* v___x_736_; lean_object* v___x_737_; lean_object* v___x_738_; 
v___x_736_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__293, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__293_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__293);
v___x_737_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__292, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__292_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__292);
v___x_738_ = l_Rat_div(v___x_737_, v___x_736_);
return v___x_738_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__295(void){
_start:
{
lean_object* v___x_739_; lean_object* v___x_740_; lean_object* v___x_741_; 
v___x_739_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__294, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__294_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__294);
v___x_740_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__291, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__291_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__291);
v___x_741_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_741_, 0, v___x_740_);
lean_ctor_set(v___x_741_, 1, v___x_739_);
return v___x_741_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__296(void){
_start:
{
lean_object* v___x_742_; lean_object* v___x_743_; lean_object* v___x_744_; lean_object* v___x_745_; 
v___x_742_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__295, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__295_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__295);
v___x_743_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__288, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__288_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__288);
v___x_744_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__284));
v___x_745_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_745_, 0, v___x_744_);
lean_ctor_set(v___x_745_, 1, v___x_743_);
lean_ctor_set(v___x_745_, 2, v___x_742_);
return v___x_745_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__298(void){
_start:
{
lean_object* v___x_747_; lean_object* v___x_748_; lean_object* v___x_749_; 
v___x_747_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__133));
v___x_748_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105);
v___x_749_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_749_, 0, v___x_748_);
lean_ctor_set(v___x_749_, 1, v___x_747_);
return v___x_749_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__299(void){
_start:
{
lean_object* v___x_750_; lean_object* v___x_751_; lean_object* v___x_752_; lean_object* v___x_753_; 
v___x_750_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119);
v___x_751_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__298, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__298_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__298);
v___x_752_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__297));
v___x_753_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_753_, 0, v___x_752_);
lean_ctor_set(v___x_753_, 1, v___x_751_);
lean_ctor_set(v___x_753_, 2, v___x_750_);
return v___x_753_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__301(void){
_start:
{
lean_object* v___x_755_; lean_object* v___x_756_; 
v___x_755_ = lean_unsigned_to_nat(9u);
v___x_756_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_755_);
return v___x_756_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__302(void){
_start:
{
lean_object* v___x_757_; lean_object* v___x_758_; lean_object* v___x_759_; 
v___x_757_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__62, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__62_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__62);
v___x_758_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__301, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__301_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__301);
v___x_759_ = l_Rat_div(v___x_758_, v___x_757_);
return v___x_759_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__303(void){
_start:
{
lean_object* v___x_760_; lean_object* v___x_761_; 
v___x_760_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__302, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__302_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__302);
v___x_761_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_761_, 0, v___x_760_);
return v___x_761_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__304(void){
_start:
{
lean_object* v___x_762_; lean_object* v___x_763_; lean_object* v___x_764_; 
v___x_762_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209);
v___x_763_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96);
v___x_764_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_764_, 0, v___x_763_);
lean_ctor_set(v___x_764_, 1, v___x_762_);
return v___x_764_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__305(void){
_start:
{
lean_object* v___x_765_; lean_object* v___x_766_; 
v___x_765_ = lean_unsigned_to_nat(88622683u);
v___x_766_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_765_);
return v___x_766_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__306(void){
_start:
{
lean_object* v___x_767_; lean_object* v___x_768_; 
v___x_767_ = lean_unsigned_to_nat(50000000u);
v___x_768_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_767_);
return v___x_768_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__307(void){
_start:
{
lean_object* v___x_769_; lean_object* v___x_770_; lean_object* v___x_771_; 
v___x_769_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__306, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__306_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__306);
v___x_770_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__305, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__305_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__305);
v___x_771_ = l_Rat_div(v___x_770_, v___x_769_);
return v___x_771_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__308(void){
_start:
{
lean_object* v___x_772_; lean_object* v___x_773_; 
v___x_772_ = lean_unsigned_to_nat(35449079u);
v___x_773_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_772_);
return v___x_773_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__309(void){
_start:
{
lean_object* v___x_774_; lean_object* v___x_775_; 
v___x_774_ = lean_unsigned_to_nat(20000000u);
v___x_775_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_774_);
return v___x_775_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__310(void){
_start:
{
lean_object* v___x_776_; lean_object* v___x_777_; lean_object* v___x_778_; 
v___x_776_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__309, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__309_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__309);
v___x_777_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__308, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__308_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__308);
v___x_778_ = l_Rat_div(v___x_777_, v___x_776_);
return v___x_778_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__311(void){
_start:
{
lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; 
v___x_779_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__310, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__310_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__310);
v___x_780_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__307, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__307_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__307);
v___x_781_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_781_, 0, v___x_780_);
lean_ctor_set(v___x_781_, 1, v___x_779_);
return v___x_781_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312(void){
_start:
{
lean_object* v___x_782_; lean_object* v___x_783_; lean_object* v___x_784_; lean_object* v___x_785_; 
v___x_782_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__311, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__311_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__311);
v___x_783_ = lean_box(6);
v___x_784_ = lean_box(0);
v___x_785_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_785_, 0, v___x_784_);
lean_ctor_set(v___x_785_, 1, v___x_783_);
lean_ctor_set(v___x_785_, 2, v___x_782_);
return v___x_785_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__313(void){
_start:
{
lean_object* v___x_786_; lean_object* v___x_787_; 
v___x_786_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312);
v___x_787_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_787_, 0, v___x_786_);
return v___x_787_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__314(void){
_start:
{
lean_object* v___x_788_; lean_object* v___x_789_; lean_object* v___x_790_; 
v___x_788_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__313, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__313_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__313);
v___x_789_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__304, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__304_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__304);
v___x_790_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_790_, 0, v___x_789_);
lean_ctor_set(v___x_790_, 1, v___x_788_);
return v___x_790_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__315(void){
_start:
{
lean_object* v___x_791_; lean_object* v___x_792_; 
v___x_791_ = lean_unsigned_to_nat(18u);
v___x_792_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_791_);
return v___x_792_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__316(void){
_start:
{
lean_object* v___x_793_; lean_object* v___x_794_; 
v___x_793_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__315, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__315_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__315);
v___x_794_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_794_, 0, v___x_793_);
return v___x_794_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__317(void){
_start:
{
lean_object* v___x_795_; lean_object* v___x_796_; lean_object* v___x_797_; 
v___x_795_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__97));
v___x_796_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__316, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__316_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__316);
v___x_797_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_797_, 0, v___x_796_);
lean_ctor_set(v___x_797_, 1, v___x_795_);
return v___x_797_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__318(void){
_start:
{
lean_object* v___x_798_; lean_object* v___x_799_; 
v___x_798_ = lean_unsigned_to_nat(424264069u);
v___x_799_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_798_);
return v___x_799_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__319(void){
_start:
{
lean_object* v___x_800_; lean_object* v___x_801_; 
v___x_800_ = lean_cstr_to_nat("100000000000000");
v___x_801_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_800_);
return v___x_801_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__320(void){
_start:
{
lean_object* v___x_802_; lean_object* v___x_803_; lean_object* v___x_804_; 
v___x_802_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__319, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__319_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__319);
v___x_803_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__318, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__318_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__318);
v___x_804_ = l_Rat_div(v___x_803_, v___x_802_);
return v___x_804_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__321(void){
_start:
{
lean_object* v___x_805_; lean_object* v___x_806_; lean_object* v___x_807_; 
v___x_805_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__320, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__320_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__320);
v___x_806_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__48);
v___x_807_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_807_, 0, v___x_806_);
lean_ctor_set(v___x_807_, 1, v___x_805_);
return v___x_807_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__322(void){
_start:
{
lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; lean_object* v___x_811_; 
v___x_808_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__321, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__321_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__321);
v___x_809_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__317, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__317_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__317);
v___x_810_ = lean_box(0);
v___x_811_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_811_, 0, v___x_810_);
lean_ctor_set(v___x_811_, 1, v___x_809_);
lean_ctor_set(v___x_811_, 2, v___x_808_);
return v___x_811_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__323(void){
_start:
{
lean_object* v___x_812_; lean_object* v___x_813_; lean_object* v___x_814_; 
v___x_812_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__322, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__322_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__322);
v___x_813_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__314, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__314_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__314);
v___x_814_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_814_, 0, v___x_813_);
lean_ctor_set(v___x_814_, 1, v___x_812_);
return v___x_814_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__324(void){
_start:
{
lean_object* v___x_815_; lean_object* v___x_816_; lean_object* v___x_817_; 
v___x_815_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__226));
v___x_816_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__323, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__323_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__323);
v___x_817_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_817_, 0, v___x_816_);
lean_ctor_set(v___x_817_, 1, v___x_815_);
return v___x_817_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__326(void){
_start:
{
lean_object* v___x_820_; lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; 
v___x_820_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199);
v___x_821_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__325));
v___x_822_ = lean_box(0);
v___x_823_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_823_, 0, v___x_822_);
lean_ctor_set(v___x_823_, 1, v___x_821_);
lean_ctor_set(v___x_823_, 2, v___x_820_);
return v___x_823_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__327(void){
_start:
{
lean_object* v___x_824_; lean_object* v___x_825_; lean_object* v___x_826_; 
v___x_824_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__326, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__326_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__326);
v___x_825_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__324, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__324_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__324);
v___x_826_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_826_, 0, v___x_825_);
lean_ctor_set(v___x_826_, 1, v___x_824_);
return v___x_826_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__329(void){
_start:
{
lean_object* v___x_829_; lean_object* v___x_830_; lean_object* v___x_831_; 
v___x_829_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__328));
v___x_830_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__327, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__327_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__327);
v___x_831_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_831_, 0, v___x_830_);
lean_ctor_set(v___x_831_, 1, v___x_829_);
return v___x_831_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__330(void){
_start:
{
lean_object* v___x_832_; lean_object* v___x_833_; lean_object* v___x_834_; 
v___x_832_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__329, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__329_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__329);
v___x_833_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94);
v___x_834_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_834_, 0, v___x_833_);
lean_ctor_set(v___x_834_, 1, v___x_832_);
return v___x_834_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__331(void){
_start:
{
lean_object* v___x_835_; lean_object* v___x_836_; lean_object* v___x_837_; 
v___x_835_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__330, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__330_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__330);
v___x_836_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__303, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__303_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__303);
v___x_837_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_837_, 0, v___x_836_);
lean_ctor_set(v___x_837_, 1, v___x_835_);
return v___x_837_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__334(void){
_start:
{
lean_object* v___x_842_; lean_object* v___x_843_; lean_object* v___x_844_; 
v___x_842_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__333));
v___x_843_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__331, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__331_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__331);
v___x_844_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_844_, 0, v___x_843_);
lean_ctor_set(v___x_844_, 1, v___x_842_);
return v___x_844_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__335(void){
_start:
{
lean_object* v___x_845_; lean_object* v___x_846_; 
v___x_845_ = lean_unsigned_to_nat(3507u);
v___x_846_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_845_);
return v___x_846_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__336(void){
_start:
{
lean_object* v___x_847_; lean_object* v___x_848_; 
v___x_847_ = lean_unsigned_to_nat(15625u);
v___x_848_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_847_);
return v___x_848_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__337(void){
_start:
{
lean_object* v___x_849_; lean_object* v___x_850_; lean_object* v___x_851_; 
v___x_849_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__336, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__336_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__336);
v___x_850_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__335, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__335_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__335);
v___x_851_ = l_Rat_div(v___x_850_, v___x_849_);
return v___x_851_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__338(void){
_start:
{
lean_object* v___x_852_; lean_object* v___x_853_; 
v___x_852_ = lean_unsigned_to_nat(5u);
v___x_853_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_852_);
return v___x_853_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__339(void){
_start:
{
lean_object* v___x_854_; lean_object* v___x_855_; lean_object* v___x_856_; 
v___x_854_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__338, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__338_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__338);
v___x_855_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__315, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__315_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__315);
v___x_856_ = l_Rat_div(v___x_855_, v___x_854_);
return v___x_856_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__340(void){
_start:
{
lean_object* v___x_857_; lean_object* v___x_858_; lean_object* v___x_859_; 
v___x_857_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__339, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__339_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__339);
v___x_858_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__337, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__337_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__337);
v___x_859_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_859_, 0, v___x_858_);
lean_ctor_set(v___x_859_, 1, v___x_857_);
return v___x_859_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__341(void){
_start:
{
lean_object* v___x_860_; lean_object* v___x_861_; lean_object* v___x_862_; lean_object* v___x_863_; 
v___x_860_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__340, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__340_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__340);
v___x_861_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__334, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__334_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__334);
v___x_862_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__300));
v___x_863_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_863_, 0, v___x_862_);
lean_ctor_set(v___x_863_, 1, v___x_861_);
lean_ctor_set(v___x_863_, 2, v___x_860_);
return v___x_863_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__344(void){
_start:
{
lean_object* v___x_867_; lean_object* v___x_868_; lean_object* v___x_869_; 
v___x_867_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__343));
v___x_868_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__327, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__327_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__327);
v___x_869_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_869_, 0, v___x_868_);
lean_ctor_set(v___x_869_, 1, v___x_867_);
return v___x_869_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__345(void){
_start:
{
lean_object* v___x_870_; lean_object* v___x_871_; lean_object* v___x_872_; 
v___x_870_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__344, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__344_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__344);
v___x_871_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94);
v___x_872_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_872_, 0, v___x_871_);
lean_ctor_set(v___x_872_, 1, v___x_870_);
return v___x_872_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__346(void){
_start:
{
lean_object* v___x_873_; lean_object* v___x_874_; lean_object* v___x_875_; 
v___x_873_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__345, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__345_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__345);
v___x_874_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__303, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__303_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__303);
v___x_875_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_875_, 0, v___x_874_);
lean_ctor_set(v___x_875_, 1, v___x_873_);
return v___x_875_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__349(void){
_start:
{
lean_object* v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; 
v___x_880_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__348));
v___x_881_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__346, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__346_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__346);
v___x_882_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_882_, 0, v___x_881_);
lean_ctor_set(v___x_882_, 1, v___x_880_);
return v___x_882_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__350(void){
_start:
{
lean_object* v___x_883_; lean_object* v___x_884_; lean_object* v___x_885_; lean_object* v___x_886_; 
v___x_883_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__340, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__340_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__340);
v___x_884_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__349, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__349_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__349);
v___x_885_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__342));
v___x_886_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_886_, 0, v___x_885_);
lean_ctor_set(v___x_886_, 1, v___x_884_);
lean_ctor_set(v___x_886_, 2, v___x_883_);
return v___x_886_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352(void){
_start:
{
lean_object* v___x_888_; lean_object* v___x_889_; 
v___x_888_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155);
v___x_889_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_889_, 0, v___x_888_);
return v___x_889_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__353(void){
_start:
{
lean_object* v___x_890_; lean_object* v___x_891_; lean_object* v___x_892_; 
v___x_890_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_891_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352);
v___x_892_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_892_, 0, v___x_891_);
lean_ctor_set(v___x_892_, 1, v___x_890_);
return v___x_892_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__354(void){
_start:
{
lean_object* v___x_893_; lean_object* v___x_894_; lean_object* v___x_895_; 
v___x_893_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__194, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__194_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__194);
v___x_894_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__353, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__353_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__353);
v___x_895_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_895_, 0, v___x_894_);
lean_ctor_set(v___x_895_, 1, v___x_893_);
return v___x_895_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__355(void){
_start:
{
lean_object* v___x_896_; lean_object* v___x_897_; lean_object* v___x_898_; 
v___x_896_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162);
v___x_897_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__96);
v___x_898_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_898_, 0, v___x_897_);
lean_ctor_set(v___x_898_, 1, v___x_896_);
return v___x_898_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__356(void){
_start:
{
lean_object* v___x_899_; lean_object* v___x_900_; lean_object* v___x_901_; 
v___x_899_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__99));
v___x_900_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__355, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__355_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__355);
v___x_901_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_901_, 0, v___x_900_);
lean_ctor_set(v___x_901_, 1, v___x_899_);
return v___x_901_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__357(void){
_start:
{
lean_object* v___x_902_; lean_object* v___x_903_; lean_object* v___x_904_; 
v___x_902_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__175);
v___x_903_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__356, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__356_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__356);
v___x_904_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_904_, 0, v___x_903_);
lean_ctor_set(v___x_904_, 1, v___x_902_);
return v___x_904_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358(void){
_start:
{
lean_object* v___x_905_; lean_object* v___x_906_; 
v___x_905_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45);
v___x_906_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_906_, 0, v___x_905_);
return v___x_906_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__359(void){
_start:
{
lean_object* v___x_907_; lean_object* v___x_908_; 
v___x_907_ = lean_unsigned_to_nat(35355339u);
v___x_908_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_907_);
return v___x_908_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__360(void){
_start:
{
lean_object* v___x_909_; lean_object* v___x_910_; 
v___x_909_ = lean_unsigned_to_nat(25000000u);
v___x_910_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_909_);
return v___x_910_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__361(void){
_start:
{
lean_object* v___x_911_; lean_object* v___x_912_; lean_object* v___x_913_; 
v___x_911_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__360, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__360_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__360);
v___x_912_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__359, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__359_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__359);
v___x_913_ = l_Rat_div(v___x_912_, v___x_911_);
return v___x_913_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__362(void){
_start:
{
lean_object* v___x_914_; lean_object* v___x_915_; 
v___x_914_ = lean_unsigned_to_nat(141421357u);
v___x_915_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_914_);
return v___x_915_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__363(void){
_start:
{
lean_object* v___x_916_; lean_object* v___x_917_; lean_object* v___x_918_; 
v___x_916_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__57);
v___x_917_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__362, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__362_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__362);
v___x_918_ = l_Rat_div(v___x_917_, v___x_916_);
return v___x_918_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__364(void){
_start:
{
lean_object* v___x_919_; lean_object* v___x_920_; lean_object* v___x_921_; 
v___x_919_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__363, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__363_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__363);
v___x_920_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__361, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__361_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__361);
v___x_921_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_921_, 0, v___x_920_);
lean_ctor_set(v___x_921_, 1, v___x_919_);
return v___x_921_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__365(void){
_start:
{
lean_object* v___x_922_; lean_object* v___x_923_; lean_object* v___x_924_; lean_object* v___x_925_; 
v___x_922_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__364, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__364_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__364);
v___x_923_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358);
v___x_924_ = lean_box(0);
v___x_925_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_925_, 0, v___x_924_);
lean_ctor_set(v___x_925_, 1, v___x_923_);
lean_ctor_set(v___x_925_, 2, v___x_922_);
return v___x_925_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366(void){
_start:
{
lean_object* v___x_926_; lean_object* v___x_927_; 
v___x_926_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__365, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__365_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__365);
v___x_927_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_927_, 0, v___x_926_);
return v___x_927_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__367(void){
_start:
{
lean_object* v___x_928_; lean_object* v___x_929_; lean_object* v___x_930_; 
v___x_928_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366);
v___x_929_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__357, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__357_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__357);
v___x_930_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_930_, 0, v___x_929_);
lean_ctor_set(v___x_930_, 1, v___x_928_);
return v___x_930_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__368(void){
_start:
{
lean_object* v___x_931_; lean_object* v___x_932_; lean_object* v___x_933_; 
v___x_931_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312);
v___x_932_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__367, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__367_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__367);
v___x_933_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_933_, 0, v___x_932_);
lean_ctor_set(v___x_933_, 1, v___x_931_);
return v___x_933_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__369(void){
_start:
{
lean_object* v___x_934_; lean_object* v___x_935_; lean_object* v___x_936_; 
v___x_934_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__138));
v___x_935_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__368, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__368_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__368);
v___x_936_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_936_, 0, v___x_935_);
lean_ctor_set(v___x_936_, 1, v___x_934_);
return v___x_936_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__370(void){
_start:
{
lean_object* v___x_937_; lean_object* v___x_938_; lean_object* v___x_939_; 
v___x_937_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__141));
v___x_938_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__369, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__369_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__369);
v___x_939_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_939_, 0, v___x_938_);
lean_ctor_set(v___x_939_, 1, v___x_937_);
return v___x_939_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__371(void){
_start:
{
lean_object* v___x_940_; lean_object* v___x_941_; lean_object* v___x_942_; 
v___x_940_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__144));
v___x_941_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__370, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__370_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__370);
v___x_942_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_942_, 0, v___x_941_);
lean_ctor_set(v___x_942_, 1, v___x_940_);
return v___x_942_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__372(void){
_start:
{
lean_object* v___x_943_; lean_object* v___x_944_; lean_object* v___x_945_; 
v___x_943_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__371, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__371_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__371);
v___x_944_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94);
v___x_945_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_945_, 0, v___x_944_);
lean_ctor_set(v___x_945_, 1, v___x_943_);
return v___x_945_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__373(void){
_start:
{
lean_object* v___x_946_; lean_object* v___x_947_; 
v___x_946_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__372, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__372_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__372);
v___x_947_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_947_, 0, v___x_946_);
lean_ctor_set(v___x_947_, 1, v___x_946_);
return v___x_947_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__374(void){
_start:
{
lean_object* v___x_948_; lean_object* v___x_949_; lean_object* v___x_950_; 
v___x_948_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__373, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__373_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__373);
v___x_949_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__354, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__354_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__354);
v___x_950_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_950_, 0, v___x_949_);
lean_ctor_set(v___x_950_, 1, v___x_948_);
return v___x_950_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__375(void){
_start:
{
lean_object* v___x_951_; lean_object* v___x_952_; lean_object* v___x_953_; 
v___x_951_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162);
v___x_952_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196);
v___x_953_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_953_, 0, v___x_952_);
lean_ctor_set(v___x_953_, 1, v___x_951_);
return v___x_953_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__376(void){
_start:
{
lean_object* v___x_954_; lean_object* v___x_955_; lean_object* v___x_956_; 
v___x_954_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209);
v___x_955_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__375, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__375_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__375);
v___x_956_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_956_, 0, v___x_955_);
lean_ctor_set(v___x_956_, 1, v___x_954_);
return v___x_956_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__377(void){
_start:
{
lean_object* v___x_957_; lean_object* v___x_958_; 
v___x_957_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__372, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__372_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__372);
v___x_958_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_958_, 0, v___x_957_);
return v___x_958_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__378(void){
_start:
{
lean_object* v___x_959_; lean_object* v___x_960_; lean_object* v___x_961_; 
v___x_959_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__377, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__377_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__377);
v___x_960_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__376, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__376_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__376);
v___x_961_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_961_, 0, v___x_960_);
lean_ctor_set(v___x_961_, 1, v___x_959_);
return v___x_961_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__379(void){
_start:
{
lean_object* v___x_962_; lean_object* v___x_963_; lean_object* v___x_964_; 
v___x_962_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221);
v___x_963_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__378, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__378_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__378);
v___x_964_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_964_, 0, v___x_963_);
lean_ctor_set(v___x_964_, 1, v___x_962_);
return v___x_964_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__380(void){
_start:
{
lean_object* v___x_965_; lean_object* v___x_966_; lean_object* v___x_967_; 
v___x_965_ = lean_box(6);
v___x_966_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__379, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__379_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__379);
v___x_967_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_967_, 0, v___x_966_);
lean_ctor_set(v___x_967_, 1, v___x_965_);
return v___x_967_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__381(void){
_start:
{
lean_object* v___x_968_; lean_object* v___x_969_; lean_object* v___x_970_; 
v___x_968_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224));
v___x_969_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__380, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__380_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__380);
v___x_970_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_970_, 0, v___x_969_);
lean_ctor_set(v___x_970_, 1, v___x_968_);
return v___x_970_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__382(void){
_start:
{
lean_object* v___x_971_; lean_object* v___x_972_; lean_object* v___x_973_; 
v___x_971_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__226));
v___x_972_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__381, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__381_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__381);
v___x_973_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_973_, 0, v___x_972_);
lean_ctor_set(v___x_973_, 1, v___x_971_);
return v___x_973_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__383(void){
_start:
{
lean_object* v___x_974_; lean_object* v___x_975_; lean_object* v___x_976_; 
v___x_974_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__229));
v___x_975_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__382, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__382_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__382);
v___x_976_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_976_, 0, v___x_975_);
lean_ctor_set(v___x_976_, 1, v___x_974_);
return v___x_976_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__384(void){
_start:
{
lean_object* v___x_977_; lean_object* v___x_978_; lean_object* v___x_979_; 
v___x_977_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__232, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__232_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__232);
v___x_978_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__383, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__383_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__383);
v___x_979_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_979_, 0, v___x_978_);
lean_ctor_set(v___x_979_, 1, v___x_977_);
return v___x_979_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__386(void){
_start:
{
lean_object* v___x_982_; lean_object* v___x_983_; lean_object* v___x_984_; 
v___x_982_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__385));
v___x_983_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__384, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__384_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__384);
v___x_984_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_984_, 0, v___x_983_);
lean_ctor_set(v___x_984_, 1, v___x_982_);
return v___x_984_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__387(void){
_start:
{
lean_object* v___x_985_; lean_object* v___x_986_; lean_object* v___x_987_; 
v___x_985_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237));
v___x_986_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__386, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__386_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__386);
v___x_987_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_987_, 0, v___x_986_);
lean_ctor_set(v___x_987_, 1, v___x_985_);
return v___x_987_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__388(void){
_start:
{
lean_object* v___x_988_; lean_object* v___x_989_; lean_object* v___x_990_; 
v___x_988_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__387, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__387_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__387);
v___x_989_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__202, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__202_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__202);
v___x_990_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_990_, 0, v___x_989_);
lean_ctor_set(v___x_990_, 1, v___x_988_);
return v___x_990_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__389(void){
_start:
{
lean_object* v___x_991_; lean_object* v___x_992_; lean_object* v___x_993_; 
v___x_991_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201);
v___x_992_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__388, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__388_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__388);
v___x_993_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_993_, 0, v___x_992_);
lean_ctor_set(v___x_993_, 1, v___x_991_);
return v___x_993_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__390(void){
_start:
{
lean_object* v___x_994_; lean_object* v___x_995_; lean_object* v___x_996_; 
v___x_994_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155);
v___x_995_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242);
v___x_996_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_996_, 0, v___x_995_);
lean_ctor_set(v___x_996_, 1, v___x_994_);
return v___x_996_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__391(void){
_start:
{
lean_object* v___x_997_; lean_object* v___x_998_; lean_object* v___x_999_; 
v___x_997_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245);
v___x_998_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__390, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__390_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__390);
v___x_999_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_999_, 0, v___x_998_);
lean_ctor_set(v___x_999_, 1, v___x_997_);
return v___x_999_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__392(void){
_start:
{
lean_object* v___x_1000_; lean_object* v___x_1001_; 
v___x_1000_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__373, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__373_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__373);
v___x_1001_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1001_, 0, v___x_1000_);
return v___x_1001_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__393(void){
_start:
{
lean_object* v___x_1002_; lean_object* v___x_1003_; lean_object* v___x_1004_; 
v___x_1002_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__392, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__392_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__392);
v___x_1003_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__391, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__391_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__391);
v___x_1004_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1004_, 0, v___x_1003_);
lean_ctor_set(v___x_1004_, 1, v___x_1002_);
return v___x_1004_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__394(void){
_start:
{
lean_object* v___x_1005_; lean_object* v___x_1006_; lean_object* v___x_1007_; 
v___x_1005_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247);
v___x_1006_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__393, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__393_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__393);
v___x_1007_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1007_, 0, v___x_1006_);
lean_ctor_set(v___x_1007_, 1, v___x_1005_);
return v___x_1007_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__395(void){
_start:
{
lean_object* v___x_1008_; lean_object* v___x_1009_; lean_object* v___x_1010_; 
v___x_1008_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249));
v___x_1009_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__394, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__394_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__394);
v___x_1010_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1010_, 0, v___x_1009_);
lean_ctor_set(v___x_1010_, 1, v___x_1008_);
return v___x_1010_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__396(void){
_start:
{
lean_object* v___x_1011_; lean_object* v___x_1012_; lean_object* v___x_1013_; 
v___x_1011_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251));
v___x_1012_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__395, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__395_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__395);
v___x_1013_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1013_, 0, v___x_1012_);
lean_ctor_set(v___x_1013_, 1, v___x_1011_);
return v___x_1013_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__397(void){
_start:
{
lean_object* v___x_1014_; lean_object* v___x_1015_; lean_object* v___x_1016_; 
v___x_1014_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__253));
v___x_1015_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__396, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__396_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__396);
v___x_1016_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1016_, 0, v___x_1015_);
lean_ctor_set(v___x_1016_, 1, v___x_1014_);
return v___x_1016_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__398(void){
_start:
{
lean_object* v___x_1017_; lean_object* v___x_1018_; lean_object* v___x_1019_; 
v___x_1017_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__256));
v___x_1018_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__397, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__397_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__397);
v___x_1019_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1019_, 0, v___x_1018_);
lean_ctor_set(v___x_1019_, 1, v___x_1017_);
return v___x_1019_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__399(void){
_start:
{
lean_object* v___x_1020_; lean_object* v___x_1021_; lean_object* v___x_1022_; 
v___x_1020_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__231));
v___x_1021_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__398, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__398_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__398);
v___x_1022_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1022_, 0, v___x_1021_);
lean_ctor_set(v___x_1022_, 1, v___x_1020_);
return v___x_1022_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__401(void){
_start:
{
lean_object* v___x_1025_; lean_object* v___x_1026_; lean_object* v___x_1027_; 
v___x_1025_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__400));
v___x_1026_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__399, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__399_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__399);
v___x_1027_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1027_, 0, v___x_1026_);
lean_ctor_set(v___x_1027_, 1, v___x_1025_);
return v___x_1027_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__402(void){
_start:
{
lean_object* v___x_1028_; lean_object* v___x_1029_; lean_object* v___x_1030_; 
v___x_1028_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__262));
v___x_1029_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__401, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__401_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__401);
v___x_1030_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1030_, 0, v___x_1029_);
lean_ctor_set(v___x_1030_, 1, v___x_1028_);
return v___x_1030_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__403(void){
_start:
{
lean_object* v___x_1031_; lean_object* v___x_1032_; lean_object* v___x_1033_; 
v___x_1031_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__402, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__402_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__402);
v___x_1032_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__389, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__389_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__389);
v___x_1033_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1033_, 0, v___x_1032_);
lean_ctor_set(v___x_1033_, 1, v___x_1031_);
return v___x_1033_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__404(void){
_start:
{
lean_object* v___x_1034_; lean_object* v___x_1035_; 
v___x_1034_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__403, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__403_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__403);
v___x_1035_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1035_, 0, v___x_1034_);
return v___x_1035_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__405(void){
_start:
{
lean_object* v___x_1036_; lean_object* v___x_1037_; lean_object* v___x_1038_; 
v___x_1036_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__404, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__404_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__404);
v___x_1037_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__374, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__374_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__374);
v___x_1038_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1038_, 0, v___x_1037_);
lean_ctor_set(v___x_1038_, 1, v___x_1036_);
return v___x_1038_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__406(void){
_start:
{
lean_object* v___x_1039_; lean_object* v___x_1040_; lean_object* v___x_1041_; 
v___x_1039_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98));
v___x_1040_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__405, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__405_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__405);
v___x_1041_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1041_, 0, v___x_1040_);
lean_ctor_set(v___x_1041_, 1, v___x_1039_);
return v___x_1041_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__407(void){
_start:
{
lean_object* v___x_1042_; lean_object* v___x_1043_; lean_object* v___x_1044_; 
v___x_1042_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268));
v___x_1043_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__406, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__406_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__406);
v___x_1044_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1044_, 0, v___x_1043_);
lean_ctor_set(v___x_1044_, 1, v___x_1042_);
return v___x_1044_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__408(void){
_start:
{
lean_object* v___x_1045_; lean_object* v___x_1046_; lean_object* v___x_1047_; 
v___x_1045_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271));
v___x_1046_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__407, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__407_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__407);
v___x_1047_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1047_, 0, v___x_1046_);
lean_ctor_set(v___x_1047_, 1, v___x_1045_);
return v___x_1047_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__409(void){
_start:
{
lean_object* v___x_1048_; lean_object* v___x_1049_; lean_object* v___x_1050_; 
v___x_1048_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__104));
v___x_1049_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__408, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__408_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__408);
v___x_1050_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1050_, 0, v___x_1049_);
lean_ctor_set(v___x_1050_, 1, v___x_1048_);
return v___x_1050_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__410(void){
_start:
{
lean_object* v___x_1051_; lean_object* v___x_1052_; lean_object* v___x_1053_; 
v___x_1051_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__274));
v___x_1052_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__409, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__409_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__409);
v___x_1053_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1053_, 0, v___x_1052_);
lean_ctor_set(v___x_1053_, 1, v___x_1051_);
return v___x_1053_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__411(void){
_start:
{
lean_object* v___x_1054_; lean_object* v___x_1055_; lean_object* v___x_1056_; 
v___x_1054_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197));
v___x_1055_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__410, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__410_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__410);
v___x_1056_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1056_, 0, v___x_1055_);
lean_ctor_set(v___x_1056_, 1, v___x_1054_);
return v___x_1056_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__412(void){
_start:
{
lean_object* v___x_1057_; lean_object* v___x_1058_; lean_object* v___x_1059_; 
v___x_1057_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__133));
v___x_1058_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__411, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__411_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__411);
v___x_1059_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1059_, 0, v___x_1058_);
lean_ctor_set(v___x_1059_, 1, v___x_1057_);
return v___x_1059_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__413(void){
_start:
{
lean_object* v___x_1060_; lean_object* v___x_1061_; 
v___x_1060_ = lean_unsigned_to_nat(388971u);
v___x_1061_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1060_);
return v___x_1061_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__414(void){
_start:
{
lean_object* v___x_1062_; 
v___x_1062_ = lean_cstr_to_nat("500000000000000000000000000");
return v___x_1062_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__415(void){
_start:
{
lean_object* v___x_1063_; lean_object* v___x_1064_; 
v___x_1063_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__414, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__414_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__414);
v___x_1064_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1063_);
return v___x_1064_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__416(void){
_start:
{
lean_object* v___x_1065_; lean_object* v___x_1066_; lean_object* v___x_1067_; 
v___x_1065_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__415, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__415_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__415);
v___x_1066_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__413, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__413_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__413);
v___x_1067_ = l_Rat_div(v___x_1066_, v___x_1065_);
return v___x_1067_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__417(void){
_start:
{
lean_object* v___x_1068_; lean_object* v___x_1069_; 
v___x_1068_ = lean_cstr_to_nat("37525200000000");
v___x_1069_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1068_);
return v___x_1069_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__418(void){
_start:
{
lean_object* v___x_1070_; lean_object* v___x_1071_; lean_object* v___x_1072_; 
v___x_1070_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__417, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__417_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__417);
v___x_1071_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__416, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__416_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__416);
v___x_1072_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1072_, 0, v___x_1071_);
lean_ctor_set(v___x_1072_, 1, v___x_1070_);
return v___x_1072_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__419(void){
_start:
{
lean_object* v___x_1073_; lean_object* v___x_1074_; lean_object* v___x_1075_; lean_object* v___x_1076_; 
v___x_1073_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__418, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__418_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__418);
v___x_1074_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__412, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__412_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__412);
v___x_1075_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__351));
v___x_1076_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1076_, 0, v___x_1075_);
lean_ctor_set(v___x_1076_, 1, v___x_1074_);
lean_ctor_set(v___x_1076_, 2, v___x_1073_);
return v___x_1076_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__421(void){
_start:
{
lean_object* v___x_1078_; lean_object* v___x_1079_; lean_object* v___x_1080_; lean_object* v___x_1081_; 
v___x_1078_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__295, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__295_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__295);
v___x_1079_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__288, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__288_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__288);
v___x_1080_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__420));
v___x_1081_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1081_, 0, v___x_1080_);
lean_ctor_set(v___x_1081_, 1, v___x_1079_);
lean_ctor_set(v___x_1081_, 2, v___x_1078_);
return v___x_1081_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__423(void){
_start:
{
lean_object* v___x_1083_; lean_object* v___x_1084_; lean_object* v___x_1085_; 
v___x_1083_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__274));
v___x_1084_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__105);
v___x_1085_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1085_, 0, v___x_1084_);
lean_ctor_set(v___x_1085_, 1, v___x_1083_);
return v___x_1085_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__424(void){
_start:
{
lean_object* v___x_1086_; lean_object* v___x_1087_; lean_object* v___x_1088_; 
v___x_1086_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__130));
v___x_1087_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__423, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__423_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__423);
v___x_1088_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1088_, 0, v___x_1087_);
lean_ctor_set(v___x_1088_, 1, v___x_1086_);
return v___x_1088_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__425(void){
_start:
{
lean_object* v___x_1089_; lean_object* v___x_1090_; lean_object* v___x_1091_; 
v___x_1089_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__133));
v___x_1090_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__424, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__424_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__424);
v___x_1091_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1091_, 0, v___x_1090_);
lean_ctor_set(v___x_1091_, 1, v___x_1089_);
return v___x_1091_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__426(void){
_start:
{
lean_object* v___x_1092_; lean_object* v___x_1093_; 
v___x_1092_ = lean_unsigned_to_nat(119209u);
v___x_1093_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1092_);
return v___x_1093_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__427(void){
_start:
{
lean_object* v___x_1094_; lean_object* v___x_1095_; 
v___x_1094_ = lean_cstr_to_nat("500000000000");
v___x_1095_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1094_);
return v___x_1095_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__428(void){
_start:
{
lean_object* v___x_1096_; lean_object* v___x_1097_; lean_object* v___x_1098_; 
v___x_1096_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__427, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__427_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__427);
v___x_1097_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__426, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__426_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__426);
v___x_1098_ = l_Rat_div(v___x_1097_, v___x_1096_);
return v___x_1098_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429(void){
_start:
{
lean_object* v___x_1099_; lean_object* v___x_1100_; 
v___x_1099_ = lean_unsigned_to_nat(64u);
v___x_1100_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1099_);
return v___x_1100_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__430(void){
_start:
{
lean_object* v___x_1101_; lean_object* v___x_1102_; lean_object* v___x_1103_; 
v___x_1101_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429);
v___x_1102_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__428, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__428_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__428);
v___x_1103_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1103_, 0, v___x_1102_);
lean_ctor_set(v___x_1103_, 1, v___x_1101_);
return v___x_1103_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__431(void){
_start:
{
lean_object* v___x_1104_; lean_object* v___x_1105_; lean_object* v___x_1106_; lean_object* v___x_1107_; 
v___x_1104_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__430, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__430_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__430);
v___x_1105_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__425, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__425_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__425);
v___x_1106_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__422));
v___x_1107_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1107_, 0, v___x_1106_);
lean_ctor_set(v___x_1107_, 1, v___x_1105_);
lean_ctor_set(v___x_1107_, 2, v___x_1104_);
return v___x_1107_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__433(void){
_start:
{
lean_object* v___x_1109_; lean_object* v___x_1110_; lean_object* v___x_1111_; 
v___x_1109_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118);
v___x_1110_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164);
v___x_1111_ = l_Rat_div(v___x_1110_, v___x_1109_);
return v___x_1111_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__434(void){
_start:
{
lean_object* v___x_1112_; lean_object* v___x_1113_; 
v___x_1112_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__433, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__433_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__433);
v___x_1113_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1113_, 0, v___x_1112_);
return v___x_1113_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__435(void){
_start:
{
lean_object* v___x_1114_; lean_object* v___x_1115_; 
v___x_1114_ = lean_unsigned_to_nat(8u);
v___x_1115_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1114_);
return v___x_1115_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__436(void){
_start:
{
lean_object* v___x_1116_; lean_object* v___x_1117_; lean_object* v___x_1118_; 
v___x_1116_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__435, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__435_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__435);
v___x_1117_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__164);
v___x_1118_ = l_Rat_div(v___x_1117_, v___x_1116_);
return v___x_1118_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__437(void){
_start:
{
lean_object* v___x_1119_; lean_object* v___x_1120_; 
v___x_1119_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__436, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__436_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__436);
v___x_1120_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1120_, 0, v___x_1119_);
return v___x_1120_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__438(void){
_start:
{
lean_object* v___x_1121_; lean_object* v___x_1122_; lean_object* v___x_1123_; 
v___x_1121_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162);
v___x_1122_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__437, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__437_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__437);
v___x_1123_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1123_, 0, v___x_1122_);
lean_ctor_set(v___x_1123_, 1, v___x_1121_);
return v___x_1123_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__439(void){
_start:
{
lean_object* v___x_1124_; lean_object* v___x_1125_; lean_object* v___x_1126_; 
v___x_1124_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209);
v___x_1125_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__438, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__438_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__438);
v___x_1126_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1126_, 0, v___x_1125_);
lean_ctor_set(v___x_1126_, 1, v___x_1124_);
return v___x_1126_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__440(void){
_start:
{
lean_object* v___x_1127_; lean_object* v___x_1128_; lean_object* v___x_1129_; 
v___x_1127_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221);
v___x_1128_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__439, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__439_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__439);
v___x_1129_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1129_, 0, v___x_1128_);
lean_ctor_set(v___x_1129_, 1, v___x_1127_);
return v___x_1129_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__441(void){
_start:
{
lean_object* v___x_1130_; lean_object* v___x_1131_; 
v___x_1130_ = lean_unsigned_to_nat(353553391u);
v___x_1131_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1130_);
return v___x_1131_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__442(void){
_start:
{
lean_object* v___x_1132_; lean_object* v___x_1133_; 
v___x_1132_ = lean_unsigned_to_nat(500000000u);
v___x_1133_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1132_);
return v___x_1133_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__443(void){
_start:
{
lean_object* v___x_1134_; lean_object* v___x_1135_; lean_object* v___x_1136_; 
v___x_1134_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__442, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__442_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__442);
v___x_1135_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__441, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__441_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__441);
v___x_1136_ = l_Rat_div(v___x_1135_, v___x_1134_);
return v___x_1136_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__444(void){
_start:
{
lean_object* v___x_1137_; lean_object* v___x_1138_; lean_object* v___x_1139_; 
v___x_1137_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__443, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__443_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__443);
v___x_1138_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__216, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__216_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__216);
v___x_1139_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1139_, 0, v___x_1138_);
lean_ctor_set(v___x_1139_, 1, v___x_1137_);
return v___x_1139_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__445(void){
_start:
{
lean_object* v___x_1140_; lean_object* v___x_1141_; lean_object* v___x_1142_; lean_object* v___x_1143_; 
v___x_1140_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__444, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__444_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__444);
v___x_1141_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__136);
v___x_1142_ = lean_box(0);
v___x_1143_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_1143_, 0, v___x_1142_);
lean_ctor_set(v___x_1143_, 1, v___x_1141_);
lean_ctor_set(v___x_1143_, 2, v___x_1140_);
return v___x_1143_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__446(void){
_start:
{
lean_object* v___x_1144_; lean_object* v___x_1145_; 
v___x_1144_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__445, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__445_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__445);
v___x_1145_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1145_, 0, v___x_1144_);
return v___x_1145_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__447(void){
_start:
{
lean_object* v___x_1146_; lean_object* v___x_1147_; lean_object* v___x_1148_; 
v___x_1146_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__446, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__446_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__446);
v___x_1147_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__440, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__440_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__440);
v___x_1148_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1148_, 0, v___x_1147_);
lean_ctor_set(v___x_1148_, 1, v___x_1146_);
return v___x_1148_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__448(void){
_start:
{
lean_object* v___x_1149_; lean_object* v___x_1150_; lean_object* v___x_1151_; 
v___x_1149_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366);
v___x_1150_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__447, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__447_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__447);
v___x_1151_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1151_, 0, v___x_1150_);
lean_ctor_set(v___x_1151_, 1, v___x_1149_);
return v___x_1151_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__449(void){
_start:
{
lean_object* v___x_1152_; lean_object* v___x_1153_; lean_object* v___x_1154_; 
v___x_1152_ = lean_box(6);
v___x_1153_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__448, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__448_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__448);
v___x_1154_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1154_, 0, v___x_1153_);
lean_ctor_set(v___x_1154_, 1, v___x_1152_);
return v___x_1154_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__450(void){
_start:
{
lean_object* v___x_1155_; lean_object* v___x_1156_; lean_object* v___x_1157_; 
v___x_1155_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224));
v___x_1156_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__449, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__449_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__449);
v___x_1157_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1157_, 0, v___x_1156_);
lean_ctor_set(v___x_1157_, 1, v___x_1155_);
return v___x_1157_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__451(void){
_start:
{
lean_object* v___x_1158_; lean_object* v___x_1159_; lean_object* v___x_1160_; 
v___x_1158_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__229));
v___x_1159_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__450, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__450_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__450);
v___x_1160_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1160_, 0, v___x_1159_);
lean_ctor_set(v___x_1160_, 1, v___x_1158_);
return v___x_1160_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__452(void){
_start:
{
lean_object* v___x_1161_; lean_object* v___x_1162_; lean_object* v___x_1163_; 
v___x_1161_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200);
v___x_1162_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__451, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__451_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__451);
v___x_1163_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1163_, 0, v___x_1162_);
lean_ctor_set(v___x_1163_, 1, v___x_1161_);
return v___x_1163_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__454(void){
_start:
{
lean_object* v___x_1166_; lean_object* v___x_1167_; lean_object* v___x_1168_; 
v___x_1166_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__453));
v___x_1167_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__452, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__452_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__452);
v___x_1168_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1168_, 0, v___x_1167_);
lean_ctor_set(v___x_1168_, 1, v___x_1166_);
return v___x_1168_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__456(void){
_start:
{
lean_object* v___x_1171_; lean_object* v___x_1172_; lean_object* v___x_1173_; 
v___x_1171_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__455));
v___x_1172_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__454, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__454_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__454);
v___x_1173_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1173_, 0, v___x_1172_);
lean_ctor_set(v___x_1173_, 1, v___x_1171_);
return v___x_1173_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__457(void){
_start:
{
lean_object* v___x_1174_; lean_object* v___x_1175_; lean_object* v___x_1176_; 
v___x_1174_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237));
v___x_1175_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__456, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__456_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__456);
v___x_1176_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1176_, 0, v___x_1175_);
lean_ctor_set(v___x_1176_, 1, v___x_1174_);
return v___x_1176_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__458(void){
_start:
{
lean_object* v___x_1177_; lean_object* v___x_1178_; lean_object* v___x_1179_; 
v___x_1177_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__457, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__457_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__457);
v___x_1178_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__434, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__434_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__434);
v___x_1179_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1179_, 0, v___x_1178_);
lean_ctor_set(v___x_1179_, 1, v___x_1177_);
return v___x_1179_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__459(void){
_start:
{
lean_object* v___x_1180_; lean_object* v___x_1181_; lean_object* v___x_1182_; 
v___x_1180_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155);
v___x_1181_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__434, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__434_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__434);
v___x_1182_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1182_, 0, v___x_1181_);
lean_ctor_set(v___x_1182_, 1, v___x_1180_);
return v___x_1182_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__460(void){
_start:
{
lean_object* v___x_1183_; lean_object* v___x_1184_; lean_object* v___x_1185_; 
v___x_1183_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245);
v___x_1184_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__459, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__459_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__459);
v___x_1185_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1185_, 0, v___x_1184_);
lean_ctor_set(v___x_1185_, 1, v___x_1183_);
return v___x_1185_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__461(void){
_start:
{
lean_object* v___x_1186_; lean_object* v___x_1187_; lean_object* v___x_1188_; 
v___x_1186_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247);
v___x_1187_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__460, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__460_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__460);
v___x_1188_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1188_, 0, v___x_1187_);
lean_ctor_set(v___x_1188_, 1, v___x_1186_);
return v___x_1188_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__462(void){
_start:
{
lean_object* v___x_1189_; lean_object* v___x_1190_; lean_object* v___x_1191_; 
v___x_1189_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249));
v___x_1190_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__461, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__461_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__461);
v___x_1191_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1191_, 0, v___x_1190_);
lean_ctor_set(v___x_1191_, 1, v___x_1189_);
return v___x_1191_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__463(void){
_start:
{
lean_object* v___x_1192_; lean_object* v___x_1193_; lean_object* v___x_1194_; 
v___x_1192_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251));
v___x_1193_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__462, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__462_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__462);
v___x_1194_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1194_, 0, v___x_1193_);
lean_ctor_set(v___x_1194_, 1, v___x_1192_);
return v___x_1194_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__464(void){
_start:
{
lean_object* v___x_1195_; lean_object* v___x_1196_; lean_object* v___x_1197_; 
v___x_1195_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__256));
v___x_1196_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__463, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__463_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__463);
v___x_1197_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1197_, 0, v___x_1196_);
lean_ctor_set(v___x_1197_, 1, v___x_1195_);
return v___x_1197_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__465(void){
_start:
{
lean_object* v___x_1198_; lean_object* v___x_1199_; lean_object* v___x_1200_; 
v___x_1198_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197));
v___x_1199_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__464, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__464_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__464);
v___x_1200_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1200_, 0, v___x_1199_);
lean_ctor_set(v___x_1200_, 1, v___x_1198_);
return v___x_1200_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__467(void){
_start:
{
lean_object* v___x_1203_; lean_object* v___x_1204_; lean_object* v___x_1205_; 
v___x_1203_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__466));
v___x_1204_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__465, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__465_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__465);
v___x_1205_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1205_, 0, v___x_1204_);
lean_ctor_set(v___x_1205_, 1, v___x_1203_);
return v___x_1205_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__469(void){
_start:
{
lean_object* v___x_1208_; lean_object* v___x_1209_; lean_object* v___x_1210_; 
v___x_1208_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__468));
v___x_1209_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__467, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__467_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__467);
v___x_1210_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1210_, 0, v___x_1209_);
lean_ctor_set(v___x_1210_, 1, v___x_1208_);
return v___x_1210_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__470(void){
_start:
{
lean_object* v___x_1211_; lean_object* v___x_1212_; lean_object* v___x_1213_; 
v___x_1211_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__262));
v___x_1212_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__469, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__469_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__469);
v___x_1213_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1213_, 0, v___x_1212_);
lean_ctor_set(v___x_1213_, 1, v___x_1211_);
return v___x_1213_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__471(void){
_start:
{
lean_object* v___x_1214_; lean_object* v___x_1215_; lean_object* v___x_1216_; 
v___x_1214_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__470, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__470_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__470);
v___x_1215_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__458, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__458_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__458);
v___x_1216_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1216_, 0, v___x_1215_);
lean_ctor_set(v___x_1216_, 1, v___x_1214_);
return v___x_1216_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__472(void){
_start:
{
lean_object* v___x_1217_; lean_object* v___x_1218_; 
v___x_1217_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__471, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__471_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__471);
v___x_1218_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1218_, 0, v___x_1217_);
return v___x_1218_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__473(void){
_start:
{
lean_object* v___x_1219_; lean_object* v___x_1220_; lean_object* v___x_1221_; 
v___x_1219_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__472, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__472_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__472);
v___x_1220_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352);
v___x_1221_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1221_, 0, v___x_1220_);
lean_ctor_set(v___x_1221_, 1, v___x_1219_);
return v___x_1221_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__474(void){
_start:
{
lean_object* v___x_1222_; lean_object* v___x_1223_; lean_object* v___x_1224_; 
v___x_1222_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_1223_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__473, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__473_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__473);
v___x_1224_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1224_, 0, v___x_1223_);
lean_ctor_set(v___x_1224_, 1, v___x_1222_);
return v___x_1224_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__475(void){
_start:
{
lean_object* v___x_1225_; lean_object* v___x_1226_; lean_object* v___x_1227_; 
v___x_1225_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98));
v___x_1226_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__474, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__474_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__474);
v___x_1227_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1227_, 0, v___x_1226_);
lean_ctor_set(v___x_1227_, 1, v___x_1225_);
return v___x_1227_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__476(void){
_start:
{
lean_object* v___x_1228_; lean_object* v___x_1229_; lean_object* v___x_1230_; 
v___x_1228_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268));
v___x_1229_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__475, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__475_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__475);
v___x_1230_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1230_, 0, v___x_1229_);
lean_ctor_set(v___x_1230_, 1, v___x_1228_);
return v___x_1230_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__477(void){
_start:
{
lean_object* v___x_1231_; lean_object* v___x_1232_; lean_object* v___x_1233_; 
v___x_1231_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271));
v___x_1232_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__476, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__476_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__476);
v___x_1233_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1233_, 0, v___x_1232_);
lean_ctor_set(v___x_1233_, 1, v___x_1231_);
return v___x_1233_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__478(void){
_start:
{
lean_object* v___x_1234_; lean_object* v___x_1235_; 
v___x_1234_ = lean_unsigned_to_nat(283519u);
v___x_1235_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1234_);
return v___x_1235_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__479(void){
_start:
{
lean_object* v___x_1236_; 
v___x_1236_ = lean_cstr_to_nat("100000000000000000000");
return v___x_1236_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__480(void){
_start:
{
lean_object* v___x_1237_; lean_object* v___x_1238_; 
v___x_1237_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__479, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__479_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__479);
v___x_1238_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1237_);
return v___x_1238_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__481(void){
_start:
{
lean_object* v___x_1239_; lean_object* v___x_1240_; lean_object* v___x_1241_; 
v___x_1239_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__480, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__480_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__480);
v___x_1240_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__478, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__478_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__478);
v___x_1241_ = l_Rat_div(v___x_1240_, v___x_1239_);
return v___x_1241_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__482(void){
_start:
{
lean_object* v___x_1242_; lean_object* v___x_1243_; 
v___x_1242_ = lean_unsigned_to_nat(168021u);
v___x_1243_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1242_);
return v___x_1243_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__483(void){
_start:
{
lean_object* v___x_1244_; lean_object* v___x_1245_; 
v___x_1244_ = lean_unsigned_to_nat(1000u);
v___x_1245_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1244_);
return v___x_1245_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__484(void){
_start:
{
lean_object* v___x_1246_; lean_object* v___x_1247_; lean_object* v___x_1248_; 
v___x_1246_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__483, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__483_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__483);
v___x_1247_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__482, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__482_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__482);
v___x_1248_ = l_Rat_div(v___x_1247_, v___x_1246_);
return v___x_1248_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__485(void){
_start:
{
lean_object* v___x_1249_; lean_object* v___x_1250_; lean_object* v___x_1251_; 
v___x_1249_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__484, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__484_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__484);
v___x_1250_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__481, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__481_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__481);
v___x_1251_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1251_, 0, v___x_1250_);
lean_ctor_set(v___x_1251_, 1, v___x_1249_);
return v___x_1251_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__486(void){
_start:
{
lean_object* v___x_1252_; lean_object* v___x_1253_; lean_object* v___x_1254_; lean_object* v___x_1255_; 
v___x_1252_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__485, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__485_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__485);
v___x_1253_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__477, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__477_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__477);
v___x_1254_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__432));
v___x_1255_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1255_, 0, v___x_1254_);
lean_ctor_set(v___x_1255_, 1, v___x_1253_);
lean_ctor_set(v___x_1255_, 2, v___x_1252_);
return v___x_1255_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__488(void){
_start:
{
lean_object* v___x_1257_; lean_object* v___x_1258_; lean_object* v___x_1259_; 
v___x_1257_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139));
v___x_1258_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_1259_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1259_, 0, v___x_1258_);
lean_ctor_set(v___x_1259_, 1, v___x_1257_);
return v___x_1259_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__489(void){
_start:
{
lean_object* v___x_1260_; lean_object* v___x_1261_; lean_object* v___x_1262_; lean_object* v___x_1263_; 
v___x_1260_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109);
v___x_1261_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__488, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__488_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__488);
v___x_1262_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__487));
v___x_1263_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1263_, 0, v___x_1262_);
lean_ctor_set(v___x_1263_, 1, v___x_1261_);
lean_ctor_set(v___x_1263_, 2, v___x_1260_);
return v___x_1263_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__491(void){
_start:
{
lean_object* v___x_1265_; lean_object* v___x_1266_; 
v___x_1265_ = lean_unsigned_to_nat(325u);
v___x_1266_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1265_);
return v___x_1266_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__492(void){
_start:
{
lean_object* v___x_1267_; lean_object* v___x_1268_; lean_object* v___x_1269_; 
v___x_1267_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429);
v___x_1268_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__491, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__491_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__491);
v___x_1269_ = l_Rat_div(v___x_1268_, v___x_1267_);
return v___x_1269_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__493(void){
_start:
{
lean_object* v___x_1270_; lean_object* v___x_1271_; 
v___x_1270_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__492, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__492_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__492);
v___x_1271_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1271_, 0, v___x_1270_);
return v___x_1271_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__494(void){
_start:
{
lean_object* v___x_1272_; lean_object* v___x_1273_; 
v___x_1272_ = lean_unsigned_to_nat(1625u);
v___x_1273_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1272_);
return v___x_1273_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__495(void){
_start:
{
lean_object* v___x_1274_; lean_object* v___x_1275_; lean_object* v___x_1276_; 
v___x_1274_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429);
v___x_1275_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__494, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__494_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__494);
v___x_1276_ = l_Rat_div(v___x_1275_, v___x_1274_);
return v___x_1276_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__496(void){
_start:
{
lean_object* v___x_1277_; lean_object* v___x_1278_; 
v___x_1277_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__495, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__495_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__495);
v___x_1278_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1278_, 0, v___x_1277_);
return v___x_1278_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__497(void){
_start:
{
lean_object* v___x_1279_; lean_object* v___x_1280_; lean_object* v___x_1281_; 
v___x_1279_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162);
v___x_1280_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__496, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__496_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__496);
v___x_1281_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1281_, 0, v___x_1280_);
lean_ctor_set(v___x_1281_, 1, v___x_1279_);
return v___x_1281_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__498(void){
_start:
{
lean_object* v___x_1282_; lean_object* v___x_1283_; lean_object* v___x_1284_; 
v___x_1282_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209);
v___x_1283_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__497, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__497_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__497);
v___x_1284_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1284_, 0, v___x_1283_);
lean_ctor_set(v___x_1284_, 1, v___x_1282_);
return v___x_1284_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__499(void){
_start:
{
lean_object* v___x_1285_; lean_object* v___x_1286_; lean_object* v___x_1287_; 
v___x_1285_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221);
v___x_1286_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__498, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__498_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__498);
v___x_1287_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1287_, 0, v___x_1286_);
lean_ctor_set(v___x_1287_, 1, v___x_1285_);
return v___x_1287_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__500(void){
_start:
{
lean_object* v___x_1288_; lean_object* v___x_1289_; lean_object* v___x_1290_; 
v___x_1288_ = lean_box(6);
v___x_1289_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__499, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__499_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__499);
v___x_1290_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1290_, 0, v___x_1289_);
lean_ctor_set(v___x_1290_, 1, v___x_1288_);
return v___x_1290_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__501(void){
_start:
{
lean_object* v___x_1291_; lean_object* v___x_1292_; lean_object* v___x_1293_; 
v___x_1291_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224));
v___x_1292_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__500, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__500_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__500);
v___x_1293_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1293_, 0, v___x_1292_);
lean_ctor_set(v___x_1293_, 1, v___x_1291_);
return v___x_1293_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__502(void){
_start:
{
lean_object* v___x_1294_; lean_object* v___x_1295_; lean_object* v___x_1296_; 
v___x_1294_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__229));
v___x_1295_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__501, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__501_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__501);
v___x_1296_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1296_, 0, v___x_1295_);
lean_ctor_set(v___x_1296_, 1, v___x_1294_);
return v___x_1296_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__504(void){
_start:
{
lean_object* v___x_1299_; lean_object* v___x_1300_; lean_object* v___x_1301_; 
v___x_1299_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__503));
v___x_1300_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__502, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__502_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__502);
v___x_1301_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1301_, 0, v___x_1300_);
lean_ctor_set(v___x_1301_, 1, v___x_1299_);
return v___x_1301_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__506(void){
_start:
{
lean_object* v___x_1304_; lean_object* v___x_1305_; lean_object* v___x_1306_; lean_object* v___x_1307_; 
v___x_1304_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__199);
v___x_1305_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__505));
v___x_1306_ = lean_box(0);
v___x_1307_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_1307_, 0, v___x_1306_);
lean_ctor_set(v___x_1307_, 1, v___x_1305_);
lean_ctor_set(v___x_1307_, 2, v___x_1304_);
return v___x_1307_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__507(void){
_start:
{
lean_object* v___x_1308_; lean_object* v___x_1309_; lean_object* v___x_1310_; 
v___x_1308_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__506, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__506_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__506);
v___x_1309_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__504, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__504_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__504);
v___x_1310_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1310_, 0, v___x_1309_);
lean_ctor_set(v___x_1310_, 1, v___x_1308_);
return v___x_1310_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__508(void){
_start:
{
lean_object* v___x_1311_; lean_object* v___x_1312_; lean_object* v___x_1313_; 
v___x_1311_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__453));
v___x_1312_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__507, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__507_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__507);
v___x_1313_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1313_, 0, v___x_1312_);
lean_ctor_set(v___x_1313_, 1, v___x_1311_);
return v___x_1313_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__509(void){
_start:
{
lean_object* v___x_1314_; lean_object* v___x_1315_; lean_object* v___x_1316_; 
v___x_1314_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237));
v___x_1315_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__508, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__508_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__508);
v___x_1316_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1316_, 0, v___x_1315_);
lean_ctor_set(v___x_1316_, 1, v___x_1314_);
return v___x_1316_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__510(void){
_start:
{
lean_object* v___x_1317_; lean_object* v___x_1318_; lean_object* v___x_1319_; 
v___x_1317_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__509, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__509_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__509);
v___x_1318_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__493, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__493_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__493);
v___x_1319_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1319_, 0, v___x_1318_);
lean_ctor_set(v___x_1319_, 1, v___x_1317_);
return v___x_1319_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__511(void){
_start:
{
lean_object* v___x_1320_; lean_object* v___x_1321_; 
v___x_1320_ = lean_unsigned_to_nat(8125u);
v___x_1321_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1320_);
return v___x_1321_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__512(void){
_start:
{
lean_object* v___x_1322_; lean_object* v___x_1323_; lean_object* v___x_1324_; 
v___x_1322_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__198, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__198_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__198);
v___x_1323_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__511, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__511_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__511);
v___x_1324_ = l_Rat_div(v___x_1323_, v___x_1322_);
return v___x_1324_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__513(void){
_start:
{
lean_object* v___x_1325_; lean_object* v___x_1326_; 
v___x_1325_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__512, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__512_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__512);
v___x_1326_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1326_, 0, v___x_1325_);
return v___x_1326_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__514(void){
_start:
{
lean_object* v___x_1327_; lean_object* v___x_1328_; lean_object* v___x_1329_; 
v___x_1327_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155);
v___x_1328_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__513, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__513_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__513);
v___x_1329_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1329_, 0, v___x_1328_);
lean_ctor_set(v___x_1329_, 1, v___x_1327_);
return v___x_1329_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__515(void){
_start:
{
lean_object* v___x_1330_; lean_object* v___x_1331_; lean_object* v___x_1332_; 
v___x_1330_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245);
v___x_1331_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__514, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__514_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__514);
v___x_1332_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1332_, 0, v___x_1331_);
lean_ctor_set(v___x_1332_, 1, v___x_1330_);
return v___x_1332_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__516(void){
_start:
{
lean_object* v___x_1333_; lean_object* v___x_1334_; lean_object* v___x_1335_; 
v___x_1333_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247);
v___x_1334_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__515, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__515_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__515);
v___x_1335_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1335_, 0, v___x_1334_);
lean_ctor_set(v___x_1335_, 1, v___x_1333_);
return v___x_1335_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__517(void){
_start:
{
lean_object* v___x_1336_; lean_object* v___x_1337_; lean_object* v___x_1338_; 
v___x_1336_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249));
v___x_1337_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__516, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__516_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__516);
v___x_1338_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1338_, 0, v___x_1337_);
lean_ctor_set(v___x_1338_, 1, v___x_1336_);
return v___x_1338_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__518(void){
_start:
{
lean_object* v___x_1339_; lean_object* v___x_1340_; lean_object* v___x_1341_; 
v___x_1339_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251));
v___x_1340_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__517, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__517_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__517);
v___x_1341_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1341_, 0, v___x_1340_);
lean_ctor_set(v___x_1341_, 1, v___x_1339_);
return v___x_1341_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__519(void){
_start:
{
lean_object* v___x_1342_; lean_object* v___x_1343_; lean_object* v___x_1344_; 
v___x_1342_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__256));
v___x_1343_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__518, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__518_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__518);
v___x_1344_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1344_, 0, v___x_1343_);
lean_ctor_set(v___x_1344_, 1, v___x_1342_);
return v___x_1344_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__521(void){
_start:
{
lean_object* v___x_1347_; lean_object* v___x_1348_; lean_object* v___x_1349_; 
v___x_1347_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__520));
v___x_1348_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__519, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__519_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__519);
v___x_1349_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1349_, 0, v___x_1348_);
lean_ctor_set(v___x_1349_, 1, v___x_1347_);
return v___x_1349_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__522(void){
_start:
{
lean_object* v___x_1350_; lean_object* v___x_1351_; lean_object* v___x_1352_; 
v___x_1350_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__505));
v___x_1351_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__521, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__521_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__521);
v___x_1352_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1352_, 0, v___x_1351_);
lean_ctor_set(v___x_1352_, 1, v___x_1350_);
return v___x_1352_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__523(void){
_start:
{
lean_object* v___x_1353_; lean_object* v___x_1354_; lean_object* v___x_1355_; 
v___x_1353_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__466));
v___x_1354_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__522, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__522_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__522);
v___x_1355_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1355_, 0, v___x_1354_);
lean_ctor_set(v___x_1355_, 1, v___x_1353_);
return v___x_1355_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__524(void){
_start:
{
lean_object* v___x_1356_; lean_object* v___x_1357_; lean_object* v___x_1358_; 
v___x_1356_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__262));
v___x_1357_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__523, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__523_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__523);
v___x_1358_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1358_, 0, v___x_1357_);
lean_ctor_set(v___x_1358_, 1, v___x_1356_);
return v___x_1358_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__525(void){
_start:
{
lean_object* v___x_1359_; lean_object* v___x_1360_; lean_object* v___x_1361_; 
v___x_1359_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__524, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__524_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__524);
v___x_1360_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__510, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__510_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__510);
v___x_1361_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1361_, 0, v___x_1360_);
lean_ctor_set(v___x_1361_, 1, v___x_1359_);
return v___x_1361_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__526(void){
_start:
{
lean_object* v___x_1362_; lean_object* v___x_1363_; 
v___x_1362_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__525, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__525_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__525);
v___x_1363_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1363_, 0, v___x_1362_);
return v___x_1363_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__527(void){
_start:
{
lean_object* v___x_1364_; lean_object* v___x_1365_; lean_object* v___x_1366_; 
v___x_1364_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__526, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__526_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__526);
v___x_1365_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352);
v___x_1366_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1366_, 0, v___x_1365_);
lean_ctor_set(v___x_1366_, 1, v___x_1364_);
return v___x_1366_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__528(void){
_start:
{
lean_object* v___x_1367_; lean_object* v___x_1368_; lean_object* v___x_1369_; 
v___x_1367_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_1368_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__527, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__527_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__527);
v___x_1369_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1369_, 0, v___x_1368_);
lean_ctor_set(v___x_1369_, 1, v___x_1367_);
return v___x_1369_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__529(void){
_start:
{
lean_object* v___x_1370_; lean_object* v___x_1371_; lean_object* v___x_1372_; 
v___x_1370_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98));
v___x_1371_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__528, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__528_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__528);
v___x_1372_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1372_, 0, v___x_1371_);
lean_ctor_set(v___x_1372_, 1, v___x_1370_);
return v___x_1372_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__530(void){
_start:
{
lean_object* v___x_1373_; lean_object* v___x_1374_; lean_object* v___x_1375_; 
v___x_1373_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268));
v___x_1374_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__529, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__529_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__529);
v___x_1375_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1375_, 0, v___x_1374_);
lean_ctor_set(v___x_1375_, 1, v___x_1373_);
return v___x_1375_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__531(void){
_start:
{
lean_object* v___x_1376_; lean_object* v___x_1377_; lean_object* v___x_1378_; 
v___x_1376_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271));
v___x_1377_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__530, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__530_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__530);
v___x_1378_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1378_, 0, v___x_1377_);
lean_ctor_set(v___x_1378_, 1, v___x_1376_);
return v___x_1378_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__532(void){
_start:
{
lean_object* v___x_1379_; lean_object* v___x_1380_; lean_object* v___x_1381_; 
v___x_1379_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139));
v___x_1380_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__531, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__531_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__531);
v___x_1381_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1381_, 0, v___x_1380_);
lean_ctor_set(v___x_1381_, 1, v___x_1379_);
return v___x_1381_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__534(void){
_start:
{
lean_object* v___x_1384_; lean_object* v___x_1385_; lean_object* v___x_1386_; 
v___x_1384_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__533));
v___x_1385_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__532, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__532_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__532);
v___x_1386_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1386_, 0, v___x_1385_);
lean_ctor_set(v___x_1386_, 1, v___x_1384_);
return v___x_1386_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__535(void){
_start:
{
lean_object* v___x_1387_; lean_object* v___x_1388_; 
v___x_1387_ = lean_unsigned_to_nat(485241u);
v___x_1388_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1387_);
return v___x_1388_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__536(void){
_start:
{
lean_object* v___x_1389_; 
v___x_1389_ = lean_cstr_to_nat("5000000000000000000000");
return v___x_1389_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__537(void){
_start:
{
lean_object* v___x_1390_; lean_object* v___x_1391_; 
v___x_1390_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__536, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__536_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__536);
v___x_1391_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1390_);
return v___x_1391_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__538(void){
_start:
{
lean_object* v___x_1392_; lean_object* v___x_1393_; lean_object* v___x_1394_; 
v___x_1392_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__537, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__537_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__537);
v___x_1393_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__535, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__535_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__535);
v___x_1394_ = l_Rat_div(v___x_1393_, v___x_1392_);
return v___x_1394_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__539(void){
_start:
{
lean_object* v___x_1395_; lean_object* v___x_1396_; 
v___x_1395_ = lean_cstr_to_nat("461853000000");
v___x_1396_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1395_);
return v___x_1396_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__540(void){
_start:
{
lean_object* v___x_1397_; lean_object* v___x_1398_; lean_object* v___x_1399_; 
v___x_1397_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__539, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__539_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__539);
v___x_1398_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__538, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__538_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__538);
v___x_1399_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1399_, 0, v___x_1398_);
lean_ctor_set(v___x_1399_, 1, v___x_1397_);
return v___x_1399_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__541(void){
_start:
{
lean_object* v___x_1400_; lean_object* v___x_1401_; lean_object* v___x_1402_; lean_object* v___x_1403_; 
v___x_1400_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__540, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__540_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__540);
v___x_1401_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__534, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__534_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__534);
v___x_1402_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__490));
v___x_1403_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1403_, 0, v___x_1402_);
lean_ctor_set(v___x_1403_, 1, v___x_1401_);
lean_ctor_set(v___x_1403_, 2, v___x_1400_);
return v___x_1403_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__543(void){
_start:
{
lean_object* v___x_1405_; lean_object* v___x_1406_; lean_object* v___x_1407_; 
v___x_1405_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__145));
v___x_1406_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__488, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__488_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__488);
v___x_1407_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1407_, 0, v___x_1406_);
lean_ctor_set(v___x_1407_, 1, v___x_1405_);
return v___x_1407_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__544(void){
_start:
{
lean_object* v___x_1408_; lean_object* v___x_1409_; lean_object* v___x_1410_; lean_object* v___x_1411_; 
v___x_1408_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__119);
v___x_1409_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__543, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__543_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__543);
v___x_1410_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__542));
v___x_1411_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1411_, 0, v___x_1410_);
lean_ctor_set(v___x_1411_, 1, v___x_1409_);
lean_ctor_set(v___x_1411_, 2, v___x_1408_);
return v___x_1411_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__546(void){
_start:
{
lean_object* v___x_1413_; lean_object* v___x_1414_; lean_object* v___x_1415_; 
v___x_1413_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__162);
v___x_1414_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358);
v___x_1415_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1415_, 0, v___x_1414_);
lean_ctor_set(v___x_1415_, 1, v___x_1413_);
return v___x_1415_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__547(void){
_start:
{
lean_object* v___x_1416_; lean_object* v___x_1417_; lean_object* v___x_1418_; 
v___x_1416_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209);
v___x_1417_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__546, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__546_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__546);
v___x_1418_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1418_, 0, v___x_1417_);
lean_ctor_set(v___x_1418_, 1, v___x_1416_);
return v___x_1418_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__548(void){
_start:
{
lean_object* v___x_1419_; lean_object* v___x_1420_; lean_object* v___x_1421_; 
v___x_1419_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221);
v___x_1420_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__547, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__547_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__547);
v___x_1421_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1421_, 0, v___x_1420_);
lean_ctor_set(v___x_1421_, 1, v___x_1419_);
return v___x_1421_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__549(void){
_start:
{
lean_object* v___x_1422_; lean_object* v___x_1423_; lean_object* v___x_1424_; 
v___x_1422_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__446, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__446_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__446);
v___x_1423_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__548, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__548_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__548);
v___x_1424_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1424_, 0, v___x_1423_);
lean_ctor_set(v___x_1424_, 1, v___x_1422_);
return v___x_1424_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__550(void){
_start:
{
lean_object* v___x_1425_; lean_object* v___x_1426_; lean_object* v___x_1427_; 
v___x_1425_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366);
v___x_1426_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__549, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__549_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__549);
v___x_1427_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1427_, 0, v___x_1426_);
lean_ctor_set(v___x_1427_, 1, v___x_1425_);
return v___x_1427_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__551(void){
_start:
{
lean_object* v___x_1428_; lean_object* v___x_1429_; lean_object* v___x_1430_; 
v___x_1428_ = lean_box(6);
v___x_1429_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__550, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__550_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__550);
v___x_1430_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1430_, 0, v___x_1429_);
lean_ctor_set(v___x_1430_, 1, v___x_1428_);
return v___x_1430_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__552(void){
_start:
{
lean_object* v___x_1431_; lean_object* v___x_1432_; lean_object* v___x_1433_; 
v___x_1431_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224));
v___x_1432_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__551, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__551_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__551);
v___x_1433_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1433_, 0, v___x_1432_);
lean_ctor_set(v___x_1433_, 1, v___x_1431_);
return v___x_1433_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__553(void){
_start:
{
lean_object* v___x_1434_; lean_object* v___x_1435_; lean_object* v___x_1436_; 
v___x_1434_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__229));
v___x_1435_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__552, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__552_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__552);
v___x_1436_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1436_, 0, v___x_1435_);
lean_ctor_set(v___x_1436_, 1, v___x_1434_);
return v___x_1436_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__554(void){
_start:
{
lean_object* v___x_1437_; lean_object* v___x_1438_; lean_object* v___x_1439_; 
v___x_1437_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__503));
v___x_1438_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__553, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__553_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__553);
v___x_1439_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1439_, 0, v___x_1438_);
lean_ctor_set(v___x_1439_, 1, v___x_1437_);
return v___x_1439_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__555(void){
_start:
{
lean_object* v___x_1440_; lean_object* v___x_1441_; lean_object* v___x_1442_; 
v___x_1440_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200);
v___x_1441_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__554, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__554_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__554);
v___x_1442_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1442_, 0, v___x_1441_);
lean_ctor_set(v___x_1442_, 1, v___x_1440_);
return v___x_1442_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__556(void){
_start:
{
lean_object* v___x_1443_; lean_object* v___x_1444_; lean_object* v___x_1445_; 
v___x_1443_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__455));
v___x_1444_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__555, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__555_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__555);
v___x_1445_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1445_, 0, v___x_1444_);
lean_ctor_set(v___x_1445_, 1, v___x_1443_);
return v___x_1445_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__557(void){
_start:
{
lean_object* v___x_1446_; lean_object* v___x_1447_; lean_object* v___x_1448_; 
v___x_1446_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237));
v___x_1447_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__556, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__556_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__556);
v___x_1448_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1448_, 0, v___x_1447_);
lean_ctor_set(v___x_1448_, 1, v___x_1446_);
return v___x_1448_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__558(void){
_start:
{
lean_object* v___x_1449_; lean_object* v___x_1450_; lean_object* v___x_1451_; 
v___x_1449_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__557, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__557_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__557);
v___x_1450_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94);
v___x_1451_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1451_, 0, v___x_1450_);
lean_ctor_set(v___x_1451_, 1, v___x_1449_);
return v___x_1451_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__559(void){
_start:
{
lean_object* v___x_1452_; lean_object* v___x_1453_; lean_object* v___x_1454_; 
v___x_1452_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245);
v___x_1453_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__155);
v___x_1454_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1454_, 0, v___x_1453_);
lean_ctor_set(v___x_1454_, 1, v___x_1452_);
return v___x_1454_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__560(void){
_start:
{
lean_object* v___x_1455_; lean_object* v___x_1456_; lean_object* v___x_1457_; 
v___x_1455_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247);
v___x_1456_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__559, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__559_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__559);
v___x_1457_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1457_, 0, v___x_1456_);
lean_ctor_set(v___x_1457_, 1, v___x_1455_);
return v___x_1457_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__561(void){
_start:
{
lean_object* v___x_1458_; lean_object* v___x_1459_; lean_object* v___x_1460_; 
v___x_1458_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249));
v___x_1459_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__560, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__560_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__560);
v___x_1460_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1460_, 0, v___x_1459_);
lean_ctor_set(v___x_1460_, 1, v___x_1458_);
return v___x_1460_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__562(void){
_start:
{
lean_object* v___x_1461_; lean_object* v___x_1462_; lean_object* v___x_1463_; 
v___x_1461_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251));
v___x_1462_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__561, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__561_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__561);
v___x_1463_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1463_, 0, v___x_1462_);
lean_ctor_set(v___x_1463_, 1, v___x_1461_);
return v___x_1463_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__563(void){
_start:
{
lean_object* v___x_1464_; lean_object* v___x_1465_; lean_object* v___x_1466_; 
v___x_1464_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__256));
v___x_1465_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__562, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__562_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__562);
v___x_1466_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1466_, 0, v___x_1465_);
lean_ctor_set(v___x_1466_, 1, v___x_1464_);
return v___x_1466_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__564(void){
_start:
{
lean_object* v___x_1467_; lean_object* v___x_1468_; lean_object* v___x_1469_; 
v___x_1467_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__520));
v___x_1468_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__563, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__563_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__563);
v___x_1469_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1469_, 0, v___x_1468_);
lean_ctor_set(v___x_1469_, 1, v___x_1467_);
return v___x_1469_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__565(void){
_start:
{
lean_object* v___x_1470_; lean_object* v___x_1471_; lean_object* v___x_1472_; 
v___x_1470_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197));
v___x_1471_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__564, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__564_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__564);
v___x_1472_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1472_, 0, v___x_1471_);
lean_ctor_set(v___x_1472_, 1, v___x_1470_);
return v___x_1472_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__566(void){
_start:
{
lean_object* v___x_1473_; lean_object* v___x_1474_; lean_object* v___x_1475_; 
v___x_1473_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__468));
v___x_1474_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__565, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__565_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__565);
v___x_1475_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1475_, 0, v___x_1474_);
lean_ctor_set(v___x_1475_, 1, v___x_1473_);
return v___x_1475_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__567(void){
_start:
{
lean_object* v___x_1476_; lean_object* v___x_1477_; lean_object* v___x_1478_; 
v___x_1476_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__262));
v___x_1477_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__566, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__566_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__566);
v___x_1478_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1478_, 0, v___x_1477_);
lean_ctor_set(v___x_1478_, 1, v___x_1476_);
return v___x_1478_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__568(void){
_start:
{
lean_object* v___x_1479_; lean_object* v___x_1480_; lean_object* v___x_1481_; 
v___x_1479_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__567, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__567_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__567);
v___x_1480_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__558, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__558_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__558);
v___x_1481_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1481_, 0, v___x_1480_);
lean_ctor_set(v___x_1481_, 1, v___x_1479_);
return v___x_1481_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__569(void){
_start:
{
lean_object* v___x_1482_; lean_object* v___x_1483_; 
v___x_1482_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__568, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__568_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__568);
v___x_1483_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1483_, 0, v___x_1482_);
return v___x_1483_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__570(void){
_start:
{
lean_object* v___x_1484_; lean_object* v___x_1485_; lean_object* v___x_1486_; 
v___x_1484_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__569, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__569_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__569);
v___x_1485_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__352);
v___x_1486_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1486_, 0, v___x_1485_);
lean_ctor_set(v___x_1486_, 1, v___x_1484_);
return v___x_1486_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__571(void){
_start:
{
lean_object* v___x_1487_; lean_object* v___x_1488_; lean_object* v___x_1489_; 
v___x_1487_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_1488_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__570, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__570_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__570);
v___x_1489_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1489_, 0, v___x_1488_);
lean_ctor_set(v___x_1489_, 1, v___x_1487_);
return v___x_1489_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__572(void){
_start:
{
lean_object* v___x_1490_; lean_object* v___x_1491_; lean_object* v___x_1492_; 
v___x_1490_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__98));
v___x_1491_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__571, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__571_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__571);
v___x_1492_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1492_, 0, v___x_1491_);
lean_ctor_set(v___x_1492_, 1, v___x_1490_);
return v___x_1492_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__573(void){
_start:
{
lean_object* v___x_1493_; lean_object* v___x_1494_; lean_object* v___x_1495_; 
v___x_1493_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268));
v___x_1494_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__572, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__572_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__572);
v___x_1495_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1495_, 0, v___x_1494_);
lean_ctor_set(v___x_1495_, 1, v___x_1493_);
return v___x_1495_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__574(void){
_start:
{
lean_object* v___x_1496_; lean_object* v___x_1497_; lean_object* v___x_1498_; 
v___x_1496_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271));
v___x_1497_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__573, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__573_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__573);
v___x_1498_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1498_, 0, v___x_1497_);
lean_ctor_set(v___x_1498_, 1, v___x_1496_);
return v___x_1498_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__575(void){
_start:
{
lean_object* v___x_1499_; lean_object* v___x_1500_; lean_object* v___x_1501_; 
v___x_1499_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139));
v___x_1500_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__574, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__574_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__574);
v___x_1501_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1501_, 0, v___x_1500_);
lean_ctor_set(v___x_1501_, 1, v___x_1499_);
return v___x_1501_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__577(void){
_start:
{
lean_object* v___x_1504_; lean_object* v___x_1505_; lean_object* v___x_1506_; 
v___x_1504_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__576));
v___x_1505_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__575, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__575_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__575);
v___x_1506_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1506_, 0, v___x_1505_);
lean_ctor_set(v___x_1506_, 1, v___x_1504_);
return v___x_1506_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__578(void){
_start:
{
lean_object* v___x_1507_; lean_object* v___x_1508_; lean_object* v___x_1509_; 
v___x_1507_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__145));
v___x_1508_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__577, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__577_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__577);
v___x_1509_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1509_, 0, v___x_1508_);
lean_ctor_set(v___x_1509_, 1, v___x_1507_);
return v___x_1509_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__579(void){
_start:
{
lean_object* v___x_1510_; lean_object* v___x_1511_; 
v___x_1510_ = lean_unsigned_to_nat(71987u);
v___x_1511_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1510_);
return v___x_1511_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__580(void){
_start:
{
lean_object* v___x_1512_; 
v___x_1512_ = lean_cstr_to_nat("500000000000000000000");
return v___x_1512_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__581(void){
_start:
{
lean_object* v___x_1513_; lean_object* v___x_1514_; 
v___x_1513_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__580, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__580_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__580);
v___x_1514_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1513_);
return v___x_1514_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__582(void){
_start:
{
lean_object* v___x_1515_; lean_object* v___x_1516_; lean_object* v___x_1517_; 
v___x_1515_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__581, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__581_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__581);
v___x_1516_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__579, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__579_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__579);
v___x_1517_ = l_Rat_div(v___x_1516_, v___x_1515_);
return v___x_1517_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__583(void){
_start:
{
lean_object* v___x_1518_; lean_object* v___x_1519_; 
v___x_1518_ = lean_cstr_to_nat("9381380000000");
v___x_1519_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1518_);
return v___x_1519_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__584(void){
_start:
{
lean_object* v___x_1520_; lean_object* v___x_1521_; lean_object* v___x_1522_; 
v___x_1520_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__583, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__583_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__583);
v___x_1521_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__582, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__582_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__582);
v___x_1522_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1522_, 0, v___x_1521_);
lean_ctor_set(v___x_1522_, 1, v___x_1520_);
return v___x_1522_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__585(void){
_start:
{
lean_object* v___x_1523_; lean_object* v___x_1524_; lean_object* v___x_1525_; lean_object* v___x_1526_; 
v___x_1523_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__584, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__584_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__584);
v___x_1524_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__578, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__578_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__578);
v___x_1525_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__545));
v___x_1526_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1526_, 0, v___x_1525_);
lean_ctor_set(v___x_1526_, 1, v___x_1524_);
lean_ctor_set(v___x_1526_, 2, v___x_1523_);
return v___x_1526_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__587(void){
_start:
{
lean_object* v___x_1528_; lean_object* v___x_1529_; lean_object* v___x_1530_; 
v___x_1528_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_1529_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196);
v___x_1530_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1530_, 0, v___x_1529_);
lean_ctor_set(v___x_1530_, 1, v___x_1528_);
return v___x_1530_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__588(void){
_start:
{
lean_object* v___x_1531_; lean_object* v___x_1532_; lean_object* v___x_1533_; 
v___x_1531_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__139));
v___x_1532_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__587, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__587_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__587);
v___x_1533_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1533_, 0, v___x_1532_);
lean_ctor_set(v___x_1533_, 1, v___x_1531_);
return v___x_1533_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__589(void){
_start:
{
lean_object* v___x_1534_; lean_object* v___x_1535_; lean_object* v___x_1536_; 
v___x_1534_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__142));
v___x_1535_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__588, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__588_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__588);
v___x_1536_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1536_, 0, v___x_1535_);
lean_ctor_set(v___x_1536_, 1, v___x_1534_);
return v___x_1536_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__590(void){
_start:
{
lean_object* v___x_1537_; lean_object* v___x_1538_; lean_object* v___x_1539_; 
v___x_1537_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__145));
v___x_1538_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__589, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__589_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__589);
v___x_1539_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1539_, 0, v___x_1538_);
lean_ctor_set(v___x_1539_, 1, v___x_1537_);
return v___x_1539_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__591(void){
_start:
{
lean_object* v___x_1540_; lean_object* v___x_1541_; 
v___x_1540_ = lean_unsigned_to_nat(12207u);
v___x_1541_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1540_);
return v___x_1541_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__592(void){
_start:
{
lean_object* v___x_1542_; lean_object* v___x_1543_; 
v___x_1542_ = lean_unsigned_to_nat(3125000u);
v___x_1543_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1542_);
return v___x_1543_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__593(void){
_start:
{
lean_object* v___x_1544_; lean_object* v___x_1545_; lean_object* v___x_1546_; 
v___x_1544_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__592, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__592_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__592);
v___x_1545_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__591, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__591_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__591);
v___x_1546_ = l_Rat_div(v___x_1545_, v___x_1544_);
return v___x_1546_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__594(void){
_start:
{
lean_object* v___x_1547_; lean_object* v___x_1548_; lean_object* v___x_1549_; 
v___x_1547_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__118);
v___x_1548_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__593, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__593_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__593);
v___x_1549_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1549_, 0, v___x_1548_);
lean_ctor_set(v___x_1549_, 1, v___x_1547_);
return v___x_1549_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__595(void){
_start:
{
lean_object* v___x_1550_; lean_object* v___x_1551_; lean_object* v___x_1552_; lean_object* v___x_1553_; 
v___x_1550_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__594, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__594_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__594);
v___x_1551_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__590, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__590_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__590);
v___x_1552_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__586));
v___x_1553_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1553_, 0, v___x_1552_);
lean_ctor_set(v___x_1553_, 1, v___x_1551_);
lean_ctor_set(v___x_1553_, 2, v___x_1550_);
return v___x_1553_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__597(void){
_start:
{
lean_object* v___x_1555_; lean_object* v___x_1556_; lean_object* v___x_1557_; 
v___x_1555_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209);
v___x_1556_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196);
v___x_1557_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1557_, 0, v___x_1556_);
lean_ctor_set(v___x_1557_, 1, v___x_1555_);
return v___x_1557_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__598(void){
_start:
{
lean_object* v___x_1558_; lean_object* v___x_1559_; lean_object* v___x_1560_; 
v___x_1558_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221);
v___x_1559_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__597, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__597_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__597);
v___x_1560_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1560_, 0, v___x_1559_);
lean_ctor_set(v___x_1560_, 1, v___x_1558_);
return v___x_1560_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__599(void){
_start:
{
lean_object* v___x_1561_; lean_object* v___x_1562_; lean_object* v___x_1563_; 
v___x_1561_ = lean_box(6);
v___x_1562_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__598, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__598_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__598);
v___x_1563_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1563_, 0, v___x_1562_);
lean_ctor_set(v___x_1563_, 1, v___x_1561_);
return v___x_1563_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__600(void){
_start:
{
lean_object* v___x_1564_; lean_object* v___x_1565_; lean_object* v___x_1566_; 
v___x_1564_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224));
v___x_1565_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__599, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__599_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__599);
v___x_1566_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1566_, 0, v___x_1565_);
lean_ctor_set(v___x_1566_, 1, v___x_1564_);
return v___x_1566_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__601(void){
_start:
{
lean_object* v___x_1567_; lean_object* v___x_1568_; lean_object* v___x_1569_; 
v___x_1567_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200);
v___x_1568_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__600, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__600_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__600);
v___x_1569_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1569_, 0, v___x_1568_);
lean_ctor_set(v___x_1569_, 1, v___x_1567_);
return v___x_1569_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__602(void){
_start:
{
lean_object* v___x_1570_; lean_object* v___x_1571_; lean_object* v___x_1572_; 
v___x_1570_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237));
v___x_1571_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__601, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__601_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__601);
v___x_1572_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1572_, 0, v___x_1571_);
lean_ctor_set(v___x_1572_, 1, v___x_1570_);
return v___x_1572_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__603(void){
_start:
{
lean_object* v___x_1573_; lean_object* v___x_1574_; lean_object* v___x_1575_; 
v___x_1573_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__602, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__602_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__602);
v___x_1574_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__196);
v___x_1575_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1575_, 0, v___x_1574_);
lean_ctor_set(v___x_1575_, 1, v___x_1573_);
return v___x_1575_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__604(void){
_start:
{
lean_object* v___x_1576_; lean_object* v___x_1577_; lean_object* v___x_1578_; 
v___x_1576_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245);
v___x_1577_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__242);
v___x_1578_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1578_, 0, v___x_1577_);
lean_ctor_set(v___x_1578_, 1, v___x_1576_);
return v___x_1578_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__605(void){
_start:
{
lean_object* v___x_1579_; lean_object* v___x_1580_; lean_object* v___x_1581_; 
v___x_1579_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247);
v___x_1580_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__604, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__604_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__604);
v___x_1581_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1581_, 0, v___x_1580_);
lean_ctor_set(v___x_1581_, 1, v___x_1579_);
return v___x_1581_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__606(void){
_start:
{
lean_object* v___x_1582_; lean_object* v___x_1583_; lean_object* v___x_1584_; 
v___x_1582_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__249));
v___x_1583_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__605, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__605_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__605);
v___x_1584_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1584_, 0, v___x_1583_);
lean_ctor_set(v___x_1584_, 1, v___x_1582_);
return v___x_1584_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__607(void){
_start:
{
lean_object* v___x_1585_; lean_object* v___x_1586_; lean_object* v___x_1587_; 
v___x_1585_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251));
v___x_1586_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__606, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__606_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__606);
v___x_1587_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1587_, 0, v___x_1586_);
lean_ctor_set(v___x_1587_, 1, v___x_1585_);
return v___x_1587_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__608(void){
_start:
{
lean_object* v___x_1588_; lean_object* v___x_1589_; lean_object* v___x_1590_; 
v___x_1588_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197));
v___x_1589_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__607, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__607_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__607);
v___x_1590_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1590_, 0, v___x_1589_);
lean_ctor_set(v___x_1590_, 1, v___x_1588_);
return v___x_1590_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__609(void){
_start:
{
lean_object* v___x_1591_; lean_object* v___x_1592_; lean_object* v___x_1593_; 
v___x_1591_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__262));
v___x_1592_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__608, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__608_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__608);
v___x_1593_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1593_, 0, v___x_1592_);
lean_ctor_set(v___x_1593_, 1, v___x_1591_);
return v___x_1593_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__610(void){
_start:
{
lean_object* v___x_1594_; lean_object* v___x_1595_; lean_object* v___x_1596_; 
v___x_1594_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__609, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__609_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__609);
v___x_1595_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__603, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__603_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__603);
v___x_1596_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1596_, 0, v___x_1595_);
lean_ctor_set(v___x_1596_, 1, v___x_1594_);
return v___x_1596_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__611(void){
_start:
{
lean_object* v___x_1597_; lean_object* v___x_1598_; 
v___x_1597_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__610, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__610_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__610);
v___x_1598_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1598_, 0, v___x_1597_);
return v___x_1598_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__612(void){
_start:
{
lean_object* v___x_1599_; lean_object* v___x_1600_; lean_object* v___x_1601_; 
v___x_1599_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_1600_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__611, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__611_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__611);
v___x_1601_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1601_, 0, v___x_1600_);
lean_ctor_set(v___x_1601_, 1, v___x_1599_);
return v___x_1601_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__613(void){
_start:
{
lean_object* v___x_1602_; lean_object* v___x_1603_; lean_object* v___x_1604_; 
v___x_1602_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268));
v___x_1603_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__612, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__612_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__612);
v___x_1604_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1604_, 0, v___x_1603_);
lean_ctor_set(v___x_1604_, 1, v___x_1602_);
return v___x_1604_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__614(void){
_start:
{
lean_object* v___x_1605_; lean_object* v___x_1606_; lean_object* v___x_1607_; 
v___x_1605_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271));
v___x_1606_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__613, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__613_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__613);
v___x_1607_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1607_, 0, v___x_1606_);
lean_ctor_set(v___x_1607_, 1, v___x_1605_);
return v___x_1607_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__615(void){
_start:
{
lean_object* v___x_1608_; lean_object* v___x_1609_; 
v___x_1608_ = lean_unsigned_to_nat(16211u);
v___x_1609_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1608_);
return v___x_1609_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__616(void){
_start:
{
lean_object* v___x_1610_; lean_object* v___x_1611_; 
v___x_1610_ = lean_cstr_to_nat("4000000000000");
v___x_1611_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1610_);
return v___x_1611_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__617(void){
_start:
{
lean_object* v___x_1612_; lean_object* v___x_1613_; lean_object* v___x_1614_; 
v___x_1612_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__616, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__616_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__616);
v___x_1613_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__615, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__615_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__615);
v___x_1614_ = l_Rat_div(v___x_1613_, v___x_1612_);
return v___x_1614_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__618(void){
_start:
{
lean_object* v___x_1615_; lean_object* v___x_1616_; 
v___x_1615_ = lean_unsigned_to_nat(81057u);
v___x_1616_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1615_);
return v___x_1616_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__619(void){
_start:
{
lean_object* v___x_1617_; lean_object* v___x_1618_; 
v___x_1617_ = lean_unsigned_to_nat(2000u);
v___x_1618_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1617_);
return v___x_1618_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__620(void){
_start:
{
lean_object* v___x_1619_; lean_object* v___x_1620_; lean_object* v___x_1621_; 
v___x_1619_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__619, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__619_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__619);
v___x_1620_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__618, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__618_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__618);
v___x_1621_ = l_Rat_div(v___x_1620_, v___x_1619_);
return v___x_1621_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__621(void){
_start:
{
lean_object* v___x_1622_; lean_object* v___x_1623_; lean_object* v___x_1624_; 
v___x_1622_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__620, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__620_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__620);
v___x_1623_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__617, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__617_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__617);
v___x_1624_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1624_, 0, v___x_1623_);
lean_ctor_set(v___x_1624_, 1, v___x_1622_);
return v___x_1624_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__622(void){
_start:
{
lean_object* v___x_1625_; lean_object* v___x_1626_; lean_object* v___x_1627_; lean_object* v___x_1628_; 
v___x_1625_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__621, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__621_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__621);
v___x_1626_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__614, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__614_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__614);
v___x_1627_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__596));
v___x_1628_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1628_, 0, v___x_1627_);
lean_ctor_set(v___x_1628_, 1, v___x_1626_);
lean_ctor_set(v___x_1628_, 2, v___x_1625_);
return v___x_1628_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__624(void){
_start:
{
lean_object* v___x_1630_; lean_object* v___x_1631_; lean_object* v___x_1632_; 
v___x_1630_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__255));
v___x_1631_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_1632_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1632_, 0, v___x_1631_);
lean_ctor_set(v___x_1632_, 1, v___x_1630_);
return v___x_1632_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__625(void){
_start:
{
lean_object* v___x_1633_; lean_object* v___x_1634_; lean_object* v___x_1635_; lean_object* v___x_1636_; 
v___x_1633_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__109);
v___x_1634_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__624, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__624_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__624);
v___x_1635_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__623));
v___x_1636_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1636_, 0, v___x_1635_);
lean_ctor_set(v___x_1636_, 1, v___x_1634_);
lean_ctor_set(v___x_1636_, 2, v___x_1633_);
return v___x_1636_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__627(void){
_start:
{
lean_object* v___x_1638_; lean_object* v___x_1639_; lean_object* v___x_1640_; 
v___x_1638_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__435, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__435_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__435);
v___x_1639_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_1640_ = l_Rat_div(v___x_1639_, v___x_1638_);
return v___x_1640_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__628(void){
_start:
{
lean_object* v___x_1641_; lean_object* v___x_1642_; 
v___x_1641_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__627, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__627_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__627);
v___x_1642_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1642_, 0, v___x_1641_);
return v___x_1642_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__629(void){
_start:
{
lean_object* v___x_1643_; lean_object* v___x_1644_; lean_object* v___x_1645_; 
v___x_1643_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209);
v___x_1644_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__628, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__628_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__628);
v___x_1645_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1645_, 0, v___x_1644_);
lean_ctor_set(v___x_1645_, 1, v___x_1643_);
return v___x_1645_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__630(void){
_start:
{
lean_object* v___x_1646_; lean_object* v___x_1647_; lean_object* v___x_1648_; 
v___x_1646_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__247);
v___x_1647_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__629, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__629_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__629);
v___x_1648_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1648_, 0, v___x_1647_);
lean_ctor_set(v___x_1648_, 1, v___x_1646_);
return v___x_1648_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__631(void){
_start:
{
lean_object* v___x_1649_; lean_object* v___x_1650_; lean_object* v___x_1651_; 
v___x_1649_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__366);
v___x_1650_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__630, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__630_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__630);
v___x_1651_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1651_, 0, v___x_1650_);
lean_ctor_set(v___x_1651_, 1, v___x_1649_);
return v___x_1651_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__632(void){
_start:
{
lean_object* v___x_1652_; lean_object* v___x_1653_; lean_object* v___x_1654_; 
v___x_1652_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__312);
v___x_1653_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__631, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__631_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__631);
v___x_1654_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1654_, 0, v___x_1653_);
lean_ctor_set(v___x_1654_, 1, v___x_1652_);
return v___x_1654_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__633(void){
_start:
{
lean_object* v___x_1655_; lean_object* v___x_1656_; lean_object* v___x_1657_; 
v___x_1655_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__211));
v___x_1656_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__632, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__632_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__632);
v___x_1657_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1657_, 0, v___x_1656_);
lean_ctor_set(v___x_1657_, 1, v___x_1655_);
return v___x_1657_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__634(void){
_start:
{
lean_object* v___x_1658_; lean_object* v___x_1659_; lean_object* v___x_1660_; 
v___x_1658_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224));
v___x_1659_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__633, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__633_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__633);
v___x_1660_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1660_, 0, v___x_1659_);
lean_ctor_set(v___x_1660_, 1, v___x_1658_);
return v___x_1660_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__635(void){
_start:
{
lean_object* v___x_1661_; lean_object* v___x_1662_; lean_object* v___x_1663_; 
v___x_1661_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__229));
v___x_1662_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__634, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__634_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__634);
v___x_1663_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1663_, 0, v___x_1662_);
lean_ctor_set(v___x_1663_, 1, v___x_1661_);
return v___x_1663_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__636(void){
_start:
{
lean_object* v___x_1664_; lean_object* v___x_1665_; lean_object* v___x_1666_; 
v___x_1664_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__635, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__635_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__635);
v___x_1665_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__628, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__628_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__628);
v___x_1666_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1666_, 0, v___x_1665_);
lean_ctor_set(v___x_1666_, 1, v___x_1664_);
return v___x_1666_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__637(void){
_start:
{
lean_object* v___x_1667_; lean_object* v___x_1668_; lean_object* v___x_1669_; 
v___x_1667_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__429);
v___x_1668_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__44);
v___x_1669_ = l_Rat_div(v___x_1668_, v___x_1667_);
return v___x_1669_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__638(void){
_start:
{
lean_object* v___x_1670_; lean_object* v___x_1671_; 
v___x_1670_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__637, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__637_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__637);
v___x_1671_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1671_, 0, v___x_1670_);
return v___x_1671_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__639(void){
_start:
{
lean_object* v___x_1672_; lean_object* v___x_1673_; lean_object* v___x_1674_; 
v___x_1672_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__245);
v___x_1673_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__638, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__638_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__638);
v___x_1674_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1674_, 0, v___x_1673_);
lean_ctor_set(v___x_1674_, 1, v___x_1672_);
return v___x_1674_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__640(void){
_start:
{
lean_object* v___x_1675_; lean_object* v___x_1676_; 
v___x_1675_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214);
v___x_1676_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1676_, 0, v___x_1675_);
lean_ctor_set(v___x_1676_, 1, v___x_1675_);
return v___x_1676_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__641(void){
_start:
{
lean_object* v___x_1677_; lean_object* v___x_1678_; 
v___x_1677_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__640, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__640_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__640);
v___x_1678_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1678_, 0, v___x_1677_);
return v___x_1678_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__642(void){
_start:
{
lean_object* v___x_1679_; lean_object* v___x_1680_; lean_object* v___x_1681_; 
v___x_1679_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__641, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__641_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__641);
v___x_1680_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__639, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__639_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__639);
v___x_1681_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1681_, 0, v___x_1680_);
lean_ctor_set(v___x_1681_, 1, v___x_1679_);
return v___x_1681_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__643(void){
_start:
{
lean_object* v___x_1682_; lean_object* v___x_1683_; lean_object* v___x_1684_; 
v___x_1682_ = lean_box(6);
v___x_1683_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__642, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__642_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__642);
v___x_1684_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1684_, 0, v___x_1683_);
lean_ctor_set(v___x_1684_, 1, v___x_1682_);
return v___x_1684_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__645(void){
_start:
{
lean_object* v___x_1687_; lean_object* v___x_1688_; lean_object* v___x_1689_; 
v___x_1687_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__644));
v___x_1688_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__643, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__643_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__643);
v___x_1689_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1689_, 0, v___x_1688_);
lean_ctor_set(v___x_1689_, 1, v___x_1687_);
return v___x_1689_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__646(void){
_start:
{
lean_object* v___x_1690_; lean_object* v___x_1691_; lean_object* v___x_1692_; 
v___x_1690_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__251));
v___x_1691_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__645, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__645_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__645);
v___x_1692_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1692_, 0, v___x_1691_);
lean_ctor_set(v___x_1692_, 1, v___x_1690_);
return v___x_1692_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__647(void){
_start:
{
lean_object* v___x_1693_; lean_object* v___x_1694_; lean_object* v___x_1695_; 
v___x_1693_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__256));
v___x_1694_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__646, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__646_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__646);
v___x_1695_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1695_, 0, v___x_1694_);
lean_ctor_set(v___x_1695_, 1, v___x_1693_);
return v___x_1695_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__648(void){
_start:
{
lean_object* v___x_1696_; lean_object* v___x_1697_; lean_object* v___x_1698_; 
v___x_1696_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__647, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__647_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__647);
v___x_1697_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__636, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__636_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__636);
v___x_1698_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1698_, 0, v___x_1697_);
lean_ctor_set(v___x_1698_, 1, v___x_1696_);
return v___x_1698_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__649(void){
_start:
{
lean_object* v___x_1699_; lean_object* v___x_1700_; 
v___x_1699_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__648, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__648_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__648);
v___x_1700_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_1700_, 0, v___x_1699_);
return v___x_1700_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__650(void){
_start:
{
lean_object* v___x_1701_; lean_object* v___x_1702_; lean_object* v___x_1703_; 
v___x_1701_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_1702_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__649, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__649_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__649);
v___x_1703_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1703_, 0, v___x_1702_);
lean_ctor_set(v___x_1703_, 1, v___x_1701_);
return v___x_1703_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__651(void){
_start:
{
lean_object* v___x_1704_; lean_object* v___x_1705_; lean_object* v___x_1706_; 
v___x_1704_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__214);
v___x_1705_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__650, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__650_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__650);
v___x_1706_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1706_, 0, v___x_1705_);
lean_ctor_set(v___x_1706_, 1, v___x_1704_);
return v___x_1706_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__653(void){
_start:
{
lean_object* v___x_1709_; lean_object* v___x_1710_; lean_object* v___x_1711_; 
v___x_1709_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__652));
v___x_1710_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__651, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__651_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__651);
v___x_1711_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1711_, 0, v___x_1710_);
lean_ctor_set(v___x_1711_, 1, v___x_1709_);
return v___x_1711_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__654(void){
_start:
{
lean_object* v___x_1712_; lean_object* v___x_1713_; lean_object* v___x_1714_; 
v___x_1712_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__212));
v___x_1713_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__653, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__653_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__653);
v___x_1714_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1714_, 0, v___x_1713_);
lean_ctor_set(v___x_1714_, 1, v___x_1712_);
return v___x_1714_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__655(void){
_start:
{
lean_object* v___x_1715_; lean_object* v___x_1716_; lean_object* v___x_1717_; 
v___x_1715_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271));
v___x_1716_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__654, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__654_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__654);
v___x_1717_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1717_, 0, v___x_1716_);
lean_ctor_set(v___x_1717_, 1, v___x_1715_);
return v___x_1717_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__656(void){
_start:
{
lean_object* v___x_1718_; lean_object* v___x_1719_; lean_object* v___x_1720_; 
v___x_1718_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__255));
v___x_1719_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__655, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__655_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__655);
v___x_1720_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1720_, 0, v___x_1719_);
lean_ctor_set(v___x_1720_, 1, v___x_1718_);
return v___x_1720_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__657(void){
_start:
{
lean_object* v___x_1721_; lean_object* v___x_1722_; lean_object* v___x_1723_; 
v___x_1721_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__533));
v___x_1722_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__656, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__656_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__656);
v___x_1723_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1723_, 0, v___x_1722_);
lean_ctor_set(v___x_1723_, 1, v___x_1721_);
return v___x_1723_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__658(void){
_start:
{
lean_object* v___x_1724_; lean_object* v___x_1725_; 
v___x_1724_ = lean_unsigned_to_nat(48411u);
v___x_1725_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1724_);
return v___x_1725_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__659(void){
_start:
{
lean_object* v___x_1726_; lean_object* v___x_1727_; 
v___x_1726_ = lean_cstr_to_nat("1000000000000000000");
v___x_1727_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1726_);
return v___x_1727_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__660(void){
_start:
{
lean_object* v___x_1728_; lean_object* v___x_1729_; lean_object* v___x_1730_; 
v___x_1728_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__659, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__659_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__659);
v___x_1729_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__658, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__658_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__658);
v___x_1730_ = l_Rat_div(v___x_1729_, v___x_1728_);
return v___x_1730_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__661(void){
_start:
{
lean_object* v___x_1731_; lean_object* v___x_1732_; 
v___x_1731_ = lean_cstr_to_nat("2187380000000");
v___x_1732_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1731_);
return v___x_1732_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__662(void){
_start:
{
lean_object* v___x_1733_; lean_object* v___x_1734_; lean_object* v___x_1735_; 
v___x_1733_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__661, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__661_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__661);
v___x_1734_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__660, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__660_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__660);
v___x_1735_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1735_, 0, v___x_1734_);
lean_ctor_set(v___x_1735_, 1, v___x_1733_);
return v___x_1735_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__663(void){
_start:
{
lean_object* v___x_1736_; lean_object* v___x_1737_; lean_object* v___x_1738_; lean_object* v___x_1739_; 
v___x_1736_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__662, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__662_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__662);
v___x_1737_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__657, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__657_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__657);
v___x_1738_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__626));
v___x_1739_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1739_, 0, v___x_1738_);
lean_ctor_set(v___x_1739_, 1, v___x_1737_);
lean_ctor_set(v___x_1739_, 2, v___x_1736_);
return v___x_1739_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__665(void){
_start:
{
lean_object* v___x_1741_; lean_object* v___x_1742_; 
v___x_1741_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__89);
v___x_1742_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1742_, 0, v___x_1741_);
return v___x_1742_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__666(void){
_start:
{
lean_object* v___x_1743_; lean_object* v___x_1744_; lean_object* v___x_1745_; 
v___x_1743_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__102);
v___x_1744_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__665, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__665_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__665);
v___x_1745_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1745_, 0, v___x_1744_);
lean_ctor_set(v___x_1745_, 1, v___x_1743_);
return v___x_1745_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__667(void){
_start:
{
lean_object* v___x_1746_; lean_object* v___x_1747_; lean_object* v___x_1748_; 
v___x_1746_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__45);
v___x_1747_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__95, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__95_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__95);
v___x_1748_ = l_Rat_div(v___x_1747_, v___x_1746_);
return v___x_1748_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__668(void){
_start:
{
lean_object* v___x_1749_; lean_object* v___x_1750_; 
v___x_1749_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__667, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__667_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__667);
v___x_1750_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1750_, 0, v___x_1749_);
return v___x_1750_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__669(void){
_start:
{
lean_object* v___x_1751_; lean_object* v___x_1752_; lean_object* v___x_1753_; 
v___x_1751_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__209);
v___x_1752_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__668, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__668_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__668);
v___x_1753_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1753_, 0, v___x_1752_);
lean_ctor_set(v___x_1753_, 1, v___x_1751_);
return v___x_1753_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__670(void){
_start:
{
lean_object* v___x_1754_; lean_object* v___x_1755_; lean_object* v___x_1756_; 
v___x_1754_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__221);
v___x_1755_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__669, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__669_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__669);
v___x_1756_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1756_, 0, v___x_1755_);
lean_ctor_set(v___x_1756_, 1, v___x_1754_);
return v___x_1756_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__671(void){
_start:
{
lean_object* v___x_1757_; lean_object* v___x_1758_; lean_object* v___x_1759_; 
v___x_1757_ = lean_box(6);
v___x_1758_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__670, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__670_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__670);
v___x_1759_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1759_, 0, v___x_1758_);
lean_ctor_set(v___x_1759_, 1, v___x_1757_);
return v___x_1759_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__672(void){
_start:
{
lean_object* v___x_1760_; lean_object* v___x_1761_; lean_object* v___x_1762_; 
v___x_1760_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__224));
v___x_1761_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__671, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__671_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__671);
v___x_1762_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1762_, 0, v___x_1761_);
lean_ctor_set(v___x_1762_, 1, v___x_1760_);
return v___x_1762_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__673(void){
_start:
{
lean_object* v___x_1763_; lean_object* v___x_1764_; lean_object* v___x_1765_; 
v___x_1763_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__200);
v___x_1764_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__672, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__672_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__672);
v___x_1765_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1765_, 0, v___x_1764_);
lean_ctor_set(v___x_1765_, 1, v___x_1763_);
return v___x_1765_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__674(void){
_start:
{
lean_object* v___x_1766_; lean_object* v___x_1767_; lean_object* v___x_1768_; 
v___x_1766_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__237));
v___x_1767_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__673, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__673_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__673);
v___x_1768_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1768_, 0, v___x_1767_);
lean_ctor_set(v___x_1768_, 1, v___x_1766_);
return v___x_1768_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__675(void){
_start:
{
lean_object* v___x_1769_; lean_object* v___x_1770_; lean_object* v___x_1771_; 
v___x_1769_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__674, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__674_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__674);
v___x_1770_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__94);
v___x_1771_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1771_, 0, v___x_1770_);
lean_ctor_set(v___x_1771_, 1, v___x_1769_);
return v___x_1771_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__676(void){
_start:
{
lean_object* v___x_1772_; lean_object* v___x_1773_; 
v___x_1772_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__675, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__675_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__675);
v___x_1773_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1773_, 0, v___x_1772_);
lean_ctor_set(v___x_1773_, 1, v___x_1772_);
return v___x_1773_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__677(void){
_start:
{
lean_object* v___x_1774_; lean_object* v___x_1775_; lean_object* v___x_1776_; 
v___x_1774_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__676, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__676_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__676);
v___x_1775_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__666, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__666_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__666);
v___x_1776_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1776_, 0, v___x_1775_);
lean_ctor_set(v___x_1776_, 1, v___x_1774_);
return v___x_1776_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__678(void){
_start:
{
lean_object* v___x_1777_; lean_object* v___x_1778_; lean_object* v___x_1779_; 
v___x_1777_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__268));
v___x_1778_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__677, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__677_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__677);
v___x_1779_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1779_, 0, v___x_1778_);
lean_ctor_set(v___x_1779_, 1, v___x_1777_);
return v___x_1779_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__679(void){
_start:
{
lean_object* v___x_1780_; lean_object* v___x_1781_; lean_object* v___x_1782_; 
v___x_1780_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__212));
v___x_1781_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__678, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__678_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__678);
v___x_1782_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1782_, 0, v___x_1781_);
lean_ctor_set(v___x_1782_, 1, v___x_1780_);
return v___x_1782_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__680(void){
_start:
{
lean_object* v___x_1783_; lean_object* v___x_1784_; lean_object* v___x_1785_; 
v___x_1783_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__271));
v___x_1784_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__679, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__679_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__679);
v___x_1785_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1785_, 0, v___x_1784_);
lean_ctor_set(v___x_1785_, 1, v___x_1783_);
return v___x_1785_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__681(void){
_start:
{
lean_object* v___x_1786_; lean_object* v___x_1787_; lean_object* v___x_1788_; 
v___x_1786_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__197));
v___x_1787_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__680, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__680_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__680);
v___x_1788_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1788_, 0, v___x_1787_);
lean_ctor_set(v___x_1788_, 1, v___x_1786_);
return v___x_1788_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__682(void){
_start:
{
lean_object* v___x_1789_; lean_object* v___x_1790_; lean_object* v___x_1791_; 
v___x_1789_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__261));
v___x_1790_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__681, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__681_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__681);
v___x_1791_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1791_, 0, v___x_1790_);
lean_ctor_set(v___x_1791_, 1, v___x_1789_);
return v___x_1791_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__683(void){
_start:
{
lean_object* v___x_1792_; lean_object* v___x_1793_; 
v___x_1792_ = lean_unsigned_to_nat(773u);
v___x_1793_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1792_);
return v___x_1793_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__684(void){
_start:
{
lean_object* v___x_1794_; lean_object* v___x_1795_; 
v___x_1794_ = lean_cstr_to_nat("50000000000000000");
v___x_1795_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1794_);
return v___x_1795_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__685(void){
_start:
{
lean_object* v___x_1796_; lean_object* v___x_1797_; lean_object* v___x_1798_; 
v___x_1796_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__684, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__684_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__684);
v___x_1797_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__683, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__683_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__683);
v___x_1798_ = l_Rat_div(v___x_1797_, v___x_1796_);
return v___x_1798_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__686(void){
_start:
{
lean_object* v___x_1799_; lean_object* v___x_1800_; 
v___x_1799_ = lean_unsigned_to_nat(5312160u);
v___x_1800_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1799_);
return v___x_1800_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__687(void){
_start:
{
lean_object* v___x_1801_; lean_object* v___x_1802_; lean_object* v___x_1803_; 
v___x_1801_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__686, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__686_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__686);
v___x_1802_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__685, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__685_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__685);
v___x_1803_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1803_, 0, v___x_1802_);
lean_ctor_set(v___x_1803_, 1, v___x_1801_);
return v___x_1803_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__688(void){
_start:
{
lean_object* v___x_1804_; lean_object* v___x_1805_; lean_object* v___x_1806_; lean_object* v___x_1807_; 
v___x_1804_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__687, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__687_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__687);
v___x_1805_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__682, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__682_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__682);
v___x_1806_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__664));
v___x_1807_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1807_, 0, v___x_1806_);
lean_ctor_set(v___x_1807_, 1, v___x_1805_);
lean_ctor_set(v___x_1807_, 2, v___x_1804_);
return v___x_1807_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__690(void){
_start:
{
lean_object* v___x_1809_; lean_object* v___x_1810_; lean_object* v___x_1811_; 
v___x_1809_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__208, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__208_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__208);
v___x_1810_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__358);
v___x_1811_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1811_, 0, v___x_1810_);
lean_ctor_set(v___x_1811_, 1, v___x_1809_);
return v___x_1811_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__691(void){
_start:
{
lean_object* v___x_1812_; lean_object* v___x_1813_; lean_object* v___x_1814_; 
v___x_1812_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__675, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__675_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__675);
v___x_1813_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__690, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__690_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__690);
v___x_1814_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1814_, 0, v___x_1813_);
lean_ctor_set(v___x_1814_, 1, v___x_1812_);
return v___x_1814_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__692(void){
_start:
{
lean_object* v___x_1815_; lean_object* v___x_1816_; lean_object* v___x_1817_; 
v___x_1815_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__220);
v___x_1816_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__691, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__691_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__691);
v___x_1817_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1817_, 0, v___x_1816_);
lean_ctor_set(v___x_1817_, 1, v___x_1815_);
return v___x_1817_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__693(void){
_start:
{
lean_object* v___x_1818_; lean_object* v___x_1819_; lean_object* v___x_1820_; 
v___x_1818_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__652));
v___x_1819_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__692, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__692_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__692);
v___x_1820_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1820_, 0, v___x_1819_);
lean_ctor_set(v___x_1820_, 1, v___x_1818_);
return v___x_1820_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__694(void){
_start:
{
lean_object* v___x_1821_; lean_object* v___x_1822_; lean_object* v___x_1823_; 
v___x_1821_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__201);
v___x_1822_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__693, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__693_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__693);
v___x_1823_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1823_, 0, v___x_1822_);
lean_ctor_set(v___x_1823_, 1, v___x_1821_);
return v___x_1823_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__695(void){
_start:
{
lean_object* v___x_1824_; lean_object* v___x_1825_; lean_object* v___x_1826_; 
v___x_1824_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__236));
v___x_1825_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__694, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__694_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__694);
v___x_1826_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1826_, 0, v___x_1825_);
lean_ctor_set(v___x_1826_, 1, v___x_1824_);
return v___x_1826_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__696(void){
_start:
{
lean_object* v___x_1827_; lean_object* v___x_1828_; 
v___x_1827_ = lean_unsigned_to_nat(175841u);
v___x_1828_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1827_);
return v___x_1828_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__697(void){
_start:
{
lean_object* v___x_1829_; lean_object* v___x_1830_; 
v___x_1829_ = lean_unsigned_to_nat(200000000u);
v___x_1830_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1829_);
return v___x_1830_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__698(void){
_start:
{
lean_object* v___x_1831_; lean_object* v___x_1832_; lean_object* v___x_1833_; 
v___x_1831_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__697, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__697_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__697);
v___x_1832_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__696, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__696_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__696);
v___x_1833_ = l_Rat_div(v___x_1832_, v___x_1831_);
return v___x_1833_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__699(void){
_start:
{
lean_object* v___x_1834_; lean_object* v___x_1835_; 
v___x_1834_ = lean_unsigned_to_nat(31831u);
v___x_1835_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1834_);
return v___x_1835_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__700(void){
_start:
{
lean_object* v___x_1836_; lean_object* v___x_1837_; 
v___x_1836_ = lean_unsigned_to_nat(25000u);
v___x_1837_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1836_);
return v___x_1837_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__701(void){
_start:
{
lean_object* v___x_1838_; lean_object* v___x_1839_; lean_object* v___x_1840_; 
v___x_1838_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__700, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__700_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__700);
v___x_1839_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__699, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__699_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__699);
v___x_1840_ = l_Rat_div(v___x_1839_, v___x_1838_);
return v___x_1840_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__702(void){
_start:
{
lean_object* v___x_1841_; lean_object* v___x_1842_; lean_object* v___x_1843_; 
v___x_1841_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__701, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__701_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__701);
v___x_1842_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__698, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__698_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__698);
v___x_1843_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1843_, 0, v___x_1842_);
lean_ctor_set(v___x_1843_, 1, v___x_1841_);
return v___x_1843_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__703(void){
_start:
{
lean_object* v___x_1844_; lean_object* v___x_1845_; lean_object* v___x_1846_; lean_object* v___x_1847_; 
v___x_1844_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__702, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__702_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__702);
v___x_1845_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__695, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__695_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__695);
v___x_1846_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__689));
v___x_1847_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1847_, 0, v___x_1846_);
lean_ctor_set(v___x_1847_, 1, v___x_1845_);
lean_ctor_set(v___x_1847_, 2, v___x_1844_);
return v___x_1847_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__705(void){
_start:
{
lean_object* v___x_1849_; lean_object* v___x_1850_; 
v___x_1849_ = lean_unsigned_to_nat(81u);
v___x_1850_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1849_);
return v___x_1850_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__706(void){
_start:
{
lean_object* v___x_1851_; lean_object* v___x_1852_; 
v___x_1851_ = lean_unsigned_to_nat(100u);
v___x_1852_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1851_);
return v___x_1852_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__707(void){
_start:
{
lean_object* v___x_1853_; lean_object* v___x_1854_; lean_object* v___x_1855_; 
v___x_1853_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__706, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__706_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__706);
v___x_1854_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__705, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__705_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__705);
v___x_1855_ = l_Rat_div(v___x_1854_, v___x_1853_);
return v___x_1855_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__708(void){
_start:
{
lean_object* v___x_1856_; lean_object* v___x_1857_; 
v___x_1856_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__707, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__707_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__707);
v___x_1857_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1857_, 0, v___x_1856_);
return v___x_1857_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__709(void){
_start:
{
lean_object* v___x_1858_; lean_object* v___x_1859_; lean_object* v___x_1860_; 
v___x_1858_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__345, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__345_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__345);
v___x_1859_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__708, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__708_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__708);
v___x_1860_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1860_, 0, v___x_1859_);
lean_ctor_set(v___x_1860_, 1, v___x_1858_);
return v___x_1860_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__710(void){
_start:
{
lean_object* v___x_1861_; lean_object* v___x_1862_; lean_object* v___x_1863_; 
v___x_1861_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__330, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__330_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__330);
v___x_1862_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__709, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__709_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__709);
v___x_1863_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1863_, 0, v___x_1862_);
lean_ctor_set(v___x_1863_, 1, v___x_1861_);
return v___x_1863_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__711(void){
_start:
{
lean_object* v___x_1864_; lean_object* v___x_1865_; lean_object* v___x_1866_; 
v___x_1864_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__348));
v___x_1865_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__710, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__710_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__710);
v___x_1866_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1866_, 0, v___x_1865_);
lean_ctor_set(v___x_1866_, 1, v___x_1864_);
return v___x_1866_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__712(void){
_start:
{
lean_object* v___x_1867_; lean_object* v___x_1868_; lean_object* v___x_1869_; 
v___x_1867_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__333));
v___x_1868_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__711, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__711_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__711);
v___x_1869_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1869_, 0, v___x_1868_);
lean_ctor_set(v___x_1869_, 1, v___x_1867_);
return v___x_1869_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__713(void){
_start:
{
lean_object* v___x_1870_; lean_object* v___x_1871_; 
v___x_1870_ = lean_unsigned_to_nat(503771u);
v___x_1871_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1870_);
return v___x_1871_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__714(void){
_start:
{
lean_object* v___x_1872_; lean_object* v___x_1873_; lean_object* v___x_1874_; 
v___x_1872_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__116, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__116_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__116);
v___x_1873_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__713, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__713_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__713);
v___x_1874_ = l_Rat_div(v___x_1873_, v___x_1872_);
return v___x_1874_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__715(void){
_start:
{
lean_object* v___x_1875_; lean_object* v___x_1876_; 
v___x_1875_ = lean_unsigned_to_nat(324u);
v___x_1876_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1875_);
return v___x_1876_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__716(void){
_start:
{
lean_object* v___x_1877_; lean_object* v___x_1878_; 
v___x_1877_ = lean_unsigned_to_nat(25u);
v___x_1878_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1877_);
return v___x_1878_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__717(void){
_start:
{
lean_object* v___x_1879_; lean_object* v___x_1880_; lean_object* v___x_1881_; 
v___x_1879_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__716, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__716_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__716);
v___x_1880_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__715, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__715_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__715);
v___x_1881_ = l_Rat_div(v___x_1880_, v___x_1879_);
return v___x_1881_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__718(void){
_start:
{
lean_object* v___x_1882_; lean_object* v___x_1883_; lean_object* v___x_1884_; 
v___x_1882_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__717, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__717_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__717);
v___x_1883_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__714, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__714_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__714);
v___x_1884_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1884_, 0, v___x_1883_);
lean_ctor_set(v___x_1884_, 1, v___x_1882_);
return v___x_1884_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__719(void){
_start:
{
lean_object* v___x_1885_; lean_object* v___x_1886_; lean_object* v___x_1887_; lean_object* v___x_1888_; 
v___x_1885_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__718, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__718_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__718);
v___x_1886_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__712, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__712_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__712);
v___x_1887_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__704));
v___x_1888_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1888_, 0, v___x_1887_);
lean_ctor_set(v___x_1888_, 1, v___x_1886_);
lean_ctor_set(v___x_1888_, 2, v___x_1885_);
return v___x_1888_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__720(void){
_start:
{
lean_object* v___x_1889_; lean_object* v___x_1890_; lean_object* v___x_1891_; 
v___x_1889_ = lean_box(0);
v___x_1890_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__719, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__719_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__719);
v___x_1891_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1891_, 0, v___x_1890_);
lean_ctor_set(v___x_1891_, 1, v___x_1889_);
return v___x_1891_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__721(void){
_start:
{
lean_object* v___x_1892_; lean_object* v___x_1893_; lean_object* v___x_1894_; 
v___x_1892_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__720, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__720_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__720);
v___x_1893_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__703, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__703_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__703);
v___x_1894_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1894_, 0, v___x_1893_);
lean_ctor_set(v___x_1894_, 1, v___x_1892_);
return v___x_1894_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__722(void){
_start:
{
lean_object* v___x_1895_; lean_object* v___x_1896_; lean_object* v___x_1897_; 
v___x_1895_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__721, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__721_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__721);
v___x_1896_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__688, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__688_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__688);
v___x_1897_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1897_, 0, v___x_1896_);
lean_ctor_set(v___x_1897_, 1, v___x_1895_);
return v___x_1897_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__723(void){
_start:
{
lean_object* v___x_1898_; lean_object* v___x_1899_; lean_object* v___x_1900_; 
v___x_1898_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__722, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__722_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__722);
v___x_1899_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__663, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__663_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__663);
v___x_1900_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1900_, 0, v___x_1899_);
lean_ctor_set(v___x_1900_, 1, v___x_1898_);
return v___x_1900_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__724(void){
_start:
{
lean_object* v___x_1901_; lean_object* v___x_1902_; lean_object* v___x_1903_; 
v___x_1901_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__723, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__723_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__723);
v___x_1902_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__625, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__625_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__625);
v___x_1903_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1903_, 0, v___x_1902_);
lean_ctor_set(v___x_1903_, 1, v___x_1901_);
return v___x_1903_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__725(void){
_start:
{
lean_object* v___x_1904_; lean_object* v___x_1905_; lean_object* v___x_1906_; 
v___x_1904_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__724, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__724_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__724);
v___x_1905_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__622, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__622_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__622);
v___x_1906_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1906_, 0, v___x_1905_);
lean_ctor_set(v___x_1906_, 1, v___x_1904_);
return v___x_1906_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__726(void){
_start:
{
lean_object* v___x_1907_; lean_object* v___x_1908_; lean_object* v___x_1909_; 
v___x_1907_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__725, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__725_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__725);
v___x_1908_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__595, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__595_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__595);
v___x_1909_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1909_, 0, v___x_1908_);
lean_ctor_set(v___x_1909_, 1, v___x_1907_);
return v___x_1909_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__727(void){
_start:
{
lean_object* v___x_1910_; lean_object* v___x_1911_; lean_object* v___x_1912_; 
v___x_1910_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__726, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__726_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__726);
v___x_1911_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__585, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__585_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__585);
v___x_1912_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1912_, 0, v___x_1911_);
lean_ctor_set(v___x_1912_, 1, v___x_1910_);
return v___x_1912_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__728(void){
_start:
{
lean_object* v___x_1913_; lean_object* v___x_1914_; lean_object* v___x_1915_; 
v___x_1913_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__727, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__727_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__727);
v___x_1914_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__544, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__544_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__544);
v___x_1915_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1915_, 0, v___x_1914_);
lean_ctor_set(v___x_1915_, 1, v___x_1913_);
return v___x_1915_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__729(void){
_start:
{
lean_object* v___x_1916_; lean_object* v___x_1917_; lean_object* v___x_1918_; 
v___x_1916_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__728, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__728_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__728);
v___x_1917_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__541, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__541_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__541);
v___x_1918_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1918_, 0, v___x_1917_);
lean_ctor_set(v___x_1918_, 1, v___x_1916_);
return v___x_1918_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__730(void){
_start:
{
lean_object* v___x_1919_; lean_object* v___x_1920_; lean_object* v___x_1921_; 
v___x_1919_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__729, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__729_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__729);
v___x_1920_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__489, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__489_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__489);
v___x_1921_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1921_, 0, v___x_1920_);
lean_ctor_set(v___x_1921_, 1, v___x_1919_);
return v___x_1921_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__731(void){
_start:
{
lean_object* v___x_1922_; lean_object* v___x_1923_; lean_object* v___x_1924_; 
v___x_1922_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__730, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__730_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__730);
v___x_1923_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__486, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__486_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__486);
v___x_1924_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1924_, 0, v___x_1923_);
lean_ctor_set(v___x_1924_, 1, v___x_1922_);
return v___x_1924_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__732(void){
_start:
{
lean_object* v___x_1925_; lean_object* v___x_1926_; lean_object* v___x_1927_; 
v___x_1925_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__731, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__731_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__731);
v___x_1926_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__431, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__431_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__431);
v___x_1927_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1927_, 0, v___x_1926_);
lean_ctor_set(v___x_1927_, 1, v___x_1925_);
return v___x_1927_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__733(void){
_start:
{
lean_object* v___x_1928_; lean_object* v___x_1929_; lean_object* v___x_1930_; 
v___x_1928_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__732, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__732_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__732);
v___x_1929_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__421, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__421_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__421);
v___x_1930_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1930_, 0, v___x_1929_);
lean_ctor_set(v___x_1930_, 1, v___x_1928_);
return v___x_1930_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__734(void){
_start:
{
lean_object* v___x_1931_; lean_object* v___x_1932_; lean_object* v___x_1933_; 
v___x_1931_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__733, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__733_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__733);
v___x_1932_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__419, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__419_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__419);
v___x_1933_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1933_, 0, v___x_1932_);
lean_ctor_set(v___x_1933_, 1, v___x_1931_);
return v___x_1933_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__735(void){
_start:
{
lean_object* v___x_1934_; lean_object* v___x_1935_; lean_object* v___x_1936_; 
v___x_1934_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__734, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__734_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__734);
v___x_1935_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__350, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__350_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__350);
v___x_1936_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1936_, 0, v___x_1935_);
lean_ctor_set(v___x_1936_, 1, v___x_1934_);
return v___x_1936_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__736(void){
_start:
{
lean_object* v___x_1937_; lean_object* v___x_1938_; lean_object* v___x_1939_; 
v___x_1937_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__735, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__735_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__735);
v___x_1938_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__341, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__341_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__341);
v___x_1939_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1939_, 0, v___x_1938_);
lean_ctor_set(v___x_1939_, 1, v___x_1937_);
return v___x_1939_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__737(void){
_start:
{
lean_object* v___x_1940_; lean_object* v___x_1941_; lean_object* v___x_1942_; 
v___x_1940_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__736, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__736_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__736);
v___x_1941_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__299, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__299_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__299);
v___x_1942_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1942_, 0, v___x_1941_);
lean_ctor_set(v___x_1942_, 1, v___x_1940_);
return v___x_1942_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__738(void){
_start:
{
lean_object* v___x_1943_; lean_object* v___x_1944_; lean_object* v___x_1945_; 
v___x_1943_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__737, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__737_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__737);
v___x_1944_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__296, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__296_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__296);
v___x_1945_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1945_, 0, v___x_1944_);
lean_ctor_set(v___x_1945_, 1, v___x_1943_);
return v___x_1945_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__739(void){
_start:
{
lean_object* v___x_1946_; lean_object* v___x_1947_; lean_object* v___x_1948_; 
v___x_1946_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__738, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__738_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__738);
v___x_1947_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__283, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__283_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__283);
v___x_1948_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1948_, 0, v___x_1947_);
lean_ctor_set(v___x_1948_, 1, v___x_1946_);
return v___x_1948_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__740(void){
_start:
{
lean_object* v___x_1949_; lean_object* v___x_1950_; lean_object* v___x_1951_; 
v___x_1949_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__739, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__739_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__739);
v___x_1950_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__125, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__125_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__125);
v___x_1951_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1951_, 0, v___x_1950_);
lean_ctor_set(v___x_1951_, 1, v___x_1949_);
return v___x_1951_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__741(void){
_start:
{
lean_object* v___x_1952_; lean_object* v___x_1953_; lean_object* v___x_1954_; 
v___x_1952_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__740, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__740_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__740);
v___x_1953_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__120, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__120_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__120);
v___x_1954_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1954_, 0, v___x_1953_);
lean_ctor_set(v___x_1954_, 1, v___x_1952_);
return v___x_1954_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__742(void){
_start:
{
lean_object* v___x_1955_; lean_object* v___x_1956_; lean_object* v___x_1957_; 
v___x_1955_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__741, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__741_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__741);
v___x_1956_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__110, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__110_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__110);
v___x_1957_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1957_, 0, v___x_1956_);
lean_ctor_set(v___x_1957_, 1, v___x_1955_);
return v___x_1957_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__743(void){
_start:
{
lean_object* v___x_1958_; lean_object* v___x_1959_; lean_object* v___x_1960_; 
v___x_1958_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__742, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__742_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__742);
v___x_1959_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__92, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__92_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__92);
v___x_1960_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1960_, 0, v___x_1959_);
lean_ctor_set(v___x_1960_, 1, v___x_1958_);
return v___x_1960_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__744(void){
_start:
{
lean_object* v___x_1961_; lean_object* v___x_1962_; lean_object* v___x_1963_; lean_object* v___x_1964_; 
v___x_1961_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__743, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__743_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__743);
v___x_1962_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__85, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__85_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__85);
v___x_1963_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__43));
v___x_1964_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1964_, 0, v___x_1963_);
lean_ctor_set(v___x_1964_, 1, v___x_1962_);
lean_ctor_set(v___x_1964_, 2, v___x_1961_);
return v___x_1964_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate(void){
_start:
{
lean_object* v___x_1965_; 
v___x_1965_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__744, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__744_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate___closed__744);
return v___x_1965_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Check(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_DeepTransformerAdam(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate = _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerAdam_certificate);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
