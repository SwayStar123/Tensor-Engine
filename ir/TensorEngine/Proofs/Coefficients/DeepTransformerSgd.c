// Lean compiler output
// Module: TensorEngine.Proofs.Coefficients.DeepTransformerSgd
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
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "std[embed]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "eps_norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "gain[ln_attn]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "std[W_q]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "std[W_k]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "blocks"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "std[W_o]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "std[W_v]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "gain[ln_mlp]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "std[W_down]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "std[W_up]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "classes[vocab]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "eta"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "gain[ln_f]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "keys"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "size[d_model]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "std[unembed]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "size[head_dim]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "gain[q_norm]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "gain[k_norm]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "size[d_ff]"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__20_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__21_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__19_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__21_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__18_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__22_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__17_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__23_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__24_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__16_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__24_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__25_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__15_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__25_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__14_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__26_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__13_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__27_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__28_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__29_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__29_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__30_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__31_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__31_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__32_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__32_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__33_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__33_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__34_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__34_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__35_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__36_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__36_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__37_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__38_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__38_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__39_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__39_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__40 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__40_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__40_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__41_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__44;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__46;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__47;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__48_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__48;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__52;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__53_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__53;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__54;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__55;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__56;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__57;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__59;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__60;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__61_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__61;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__62;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__63_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__63;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__64_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__64;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__65_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__65;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__66_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__66;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__67_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__67;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__68_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__68;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__69_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__69;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__70_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__70;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__71_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__71;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__72_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__72;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__73_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__73;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__74_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__74;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__75_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__75;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__76_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__76;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__77_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__77;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__78_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__78;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__79_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__79;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 39, .m_capacity = 39, .m_length = 38, .m_data = "sigma[embed]: ms(embed) at init, exact"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__80 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__80_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__81 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__81_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__81_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__81_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__82 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__82_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__84_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__84;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__85_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__85;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__86_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__86;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 49, .m_capacity = 49, .m_length = 48, .m_data = "sigma[ln_attn]: ms(ln_attn) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__87 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__87_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__89_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__89;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__90_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__90;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__91 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__91_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__82_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__91_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__92 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__92_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__92_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__93 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__93_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__94_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__94;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__95_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__95;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__97_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__97 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__97_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__98_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__97_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__97_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__98 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__98_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__100_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__100;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__101_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__101;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__102_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__102;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__104_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__104;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__105_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 41, .m_capacity = 41, .m_length = 40, .m_data = "sigma[W_q]: ms(W_q) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__105 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__105_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__106_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(3) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__106 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__106_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__107_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__106_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__106_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__107 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__107_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__108_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__108;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__109_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__109;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__110_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__110;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__111_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__111;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__114_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__114;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__115_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 41, .m_capacity = 41, .m_length = 40, .m_data = "sigma[W_k]: ms(W_k) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__115 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__115_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__116_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__116 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__116_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__117_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__116_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__116_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__117 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__117_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__118_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__118;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__119_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__119;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__120_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 173, .m_capacity = 173, .m_length = 172, .m_data = "mu[W_v]: ms(change of attn at fixed probabilities = k dW x_bar, x_bar = sum_j p_j ln_attn_j; at most the largest change of W_v over the visible keys) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__120 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__120_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__121_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__121 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__121_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__122_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__121_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__98_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__122 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__122_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__123_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__123 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__123_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__124_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__123_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__123_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__124 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__124_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__125_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__122_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__124_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__125 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__125_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__126_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(7) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__126 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__126_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__127_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__126_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__126_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__127 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__127_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__128_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__125_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__127_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__128 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__128_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__129_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__82_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__128_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__129 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__129_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__130_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__130;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__131_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__131;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__132_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(8) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__132 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__132_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__133_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__132_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__132_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__133 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__133_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__134_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__134;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__135_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(9) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__135 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__135_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__136_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__135_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__135_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__136 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__136_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__137_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__137;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__138_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(10) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__138 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__138_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__139_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__138_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__138_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__139 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__139_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__140_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__140;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__141_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__141;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__142_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__98_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__124_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__142 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__142_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__143_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__142_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__127_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__143 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__143_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__144_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__144;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__145_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__145;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__146_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__146;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__147_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__147;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__148_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__148;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__149_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__149;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__150_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__150;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__152_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__152;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__153_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__153;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__154_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__154;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__155_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__155;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__156_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__156;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__157_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__157;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__158_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__158;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__159_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__159;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__160_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__160;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__161_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__161;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__162_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__162;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__163_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__163;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__164_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__164;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__165_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__165;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__166_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__166;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__167_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__167;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__168_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__168;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__169_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__169;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__170_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__170;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__171_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__171;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__172_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__172;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__173_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__173;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__174_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__174;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__175_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__175;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__177_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__177;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__178_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(11) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__178 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__178_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__179_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__178_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__179 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__179_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__180_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 4}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__179_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__180 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__180_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__182_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__182;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__183_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(12) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__183 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__183_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__184_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__183_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__183_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__184 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__184_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__185_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__185;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__186_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__98_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__97_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__186 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__186_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__187_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__186_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__97_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__187 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__187_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__188_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__188;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__189_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(13) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__189 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__189_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__190_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__189_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__189_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__190 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__190_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__191_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__191;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__192_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(14) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__192 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__192_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__193_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__192_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__192_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__193 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__193_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__194_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__193_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__194 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__194_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__195_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__195;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__196_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(15) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__196 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__196_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__197_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__197;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__198_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__198;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__199_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(16) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__199 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__199_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__199_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__199_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__201_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__201;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__202_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__202;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__203_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__203;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__204_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__204;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__205_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__205;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__206_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__206;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__207_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__207;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__208_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__208;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__209_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 87, .m_capacity = 87, .m_length = 86, .m_data = "mu[W_v] side: depth reverse-triangle bracket > 0 for every depth ratio N >= L0 = 16384"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__209 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__209_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__210_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__210;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__211_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__211;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__212_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__212;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__213_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__213;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__214_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__214;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__215_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__215;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__216_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__216;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__217_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__217;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__218_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__218;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__219_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__219;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__220_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__220;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__221_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__221;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__222_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__222;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__223_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__223;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__224_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__224;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__225_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__225;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__226_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__226;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__227_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__227;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__228_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__228;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__229_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__229;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__230_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__230;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__231_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__231;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__232_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 41, .m_capacity = 41, .m_length = 40, .m_data = "sigma[W_v]: ms(W_v) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__232 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__232_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__233_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__233;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__234_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__234;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__235_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "sigma[q_norm]: ms(q_norm) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__235 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__235_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__236_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__236;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__237_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__237;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__238_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__238;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__239_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__239;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__240_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__240;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__241_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__241;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__242_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__242;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__243_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__243;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__244_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__244;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__245_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__245;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__246_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__246;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__247_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__247;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__248_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__248;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__249_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__249;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__250_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__250;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__251_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__251;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__252_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__252;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__253_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__253;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__254_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__254;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__255_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__255;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__256_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__256;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__257_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__257;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__258_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__258;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__259_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__259;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__260_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__260;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__261_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__261;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__262_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__262;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__263_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__263;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__264_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__264;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__265_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__97_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__265 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__265_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__266_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__266;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__267_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(17) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__267 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__267_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__268_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__268;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__269_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__269;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__270_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__106_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__270 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__270_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__271_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__271;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__272_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__272;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__273_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__273;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__274_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(18) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__274 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__274_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__275_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__274_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__274_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__275 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__275_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__276_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__276;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__277_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__277;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__278_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__278;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__279_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__279;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__280_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__280;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__281_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__281;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__282_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__282;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__283_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__283;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__284_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "sigma[k_norm]: ms(k_norm) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__284 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__284_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__285_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__116_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__285 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__285_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__286_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__286;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__287_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__287;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__288_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__288;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__289_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(19) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__289 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__289_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__290_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__289_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__289_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__290 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__290_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__291_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__291;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__292_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__292;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__293_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 59, .m_capacity = 59, .m_length = 58, .m_data = "mu[W_o]: ms(change of W_o = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__293 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__293_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__294_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__127_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__126_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__294 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__294_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__295_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__294_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__126_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__295 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__295_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__296_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__296;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__297_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__297;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__298_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__298;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__299_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__299;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__300_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__300;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__301_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__301;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__302_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__302;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__303_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__303;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__304_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__304;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__305_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 87, .m_capacity = 87, .m_length = 86, .m_data = "mu[W_o] side: depth reverse-triangle bracket > 0 for every depth ratio N >= L0 = 16384"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__305 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__305_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__306_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__306;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__307_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 41, .m_capacity = 41, .m_length = 40, .m_data = "sigma[W_o]: ms(W_o) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__307 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__307_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__308_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__192_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__308 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__308_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__309_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__309;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__310_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__310;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__311_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__311;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__312_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__312;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__313_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__313;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__314_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__314;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__315_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__315;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__316_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__316;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__317_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__317;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__318_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 71, .m_capacity = 71, .m_length = 70, .m_data = "mu[ln_mlp]: ms(change of ln_mlp = k dg * x_hat) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__318 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__318_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__319_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__319;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__320_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__320;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__321_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__321;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__322_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__322;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__323_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__323;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__324_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__324;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__325_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__325;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__326_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__196_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__326 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__326_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__327_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__327;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__328_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__328;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__329_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__329;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__330_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__330;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__331_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__331;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__332_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__332;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__333_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__333;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__334_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__334;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__335_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__335;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__336_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__336;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__337_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__337;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__338_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__338;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__339_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "sigma[ln_mlp]: ms(ln_mlp) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__339 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__339_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__340_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__340;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__341_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__341;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__342_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 61, .m_capacity = 61, .m_length = 60, .m_data = "mu[W_up]: ms(change of W_up = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__342 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__342_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__343_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__133_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__132_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__343 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__343_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__344_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__343_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__132_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__344 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__344_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__345_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__345;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__346_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(20) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__346 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__346_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__347_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__346_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__347 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__347_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__348_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__348;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__349_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__196_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__196_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__349 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__349_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__350_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__350;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__351_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__351;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__352_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__352;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__353_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__353;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__354_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__354;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__355_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__355;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__356_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__356;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__357_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__357;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__358_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__358;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__359_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__359;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__360_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 43, .m_capacity = 43, .m_length = 42, .m_data = "sigma[W_up]: ms(W_up) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__360 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__360_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__361_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__361;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__362_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__362;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__363_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 65, .m_capacity = 65, .m_length = 64, .m_data = "mu[W_down]: ms(change of W_down = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__363 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__363_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__364_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__364;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__365_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__365;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__366_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__366;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__367_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__367;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__368_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__368;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__369_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__369;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__370_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__370;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__371_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__371;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__372_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__346_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__346_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__372 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__372_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__373_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__373;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__374_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__374;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__375_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__139_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__138_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__375 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__375_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__376_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__375_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__138_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__376 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__376_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__377_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__377;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__378_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__378;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__379_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__379;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__380_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__380;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__381_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__381;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__382_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__382;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__383_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__383;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__384_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__384;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__385_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "sigma[W_down]: ms(W_down) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__385 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__385_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__386_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__386;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__387_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__387;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__388_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__388;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__389_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__389;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__390_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__390;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__391_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__391;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__392_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__392;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__393_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__393;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__394_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__394;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__395_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 67, .m_capacity = 67, .m_length = 66, .m_data = "mu[ln_f]: ms(change of ln_f = k dg * x_hat) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__395 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__395_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__396_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__396;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__397_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__397;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__398_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__398;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__399_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__399;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__400_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__400;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__401_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__401;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__402_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__402;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__403_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__403;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__404_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__404;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__405_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__405;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__406_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__406;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__407_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__407;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__408_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 43, .m_capacity = 43, .m_length = 42, .m_data = "sigma[ln_f]: ms(ln_f) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__408 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__408_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__409_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__409;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__410_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__410;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__411_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 67, .m_capacity = 67, .m_length = 66, .m_data = "mu[unembed]: ms(change of unembed = k dW x) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__411 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__411_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__412_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__412;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__413_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__413;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__414_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__190_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__189_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__414 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__414_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__415_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__414_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__189_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__415 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__415_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__416_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__416;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__417_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__417;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__418_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__418;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__419_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__419;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__420_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__420;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__421_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__421;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__422_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__422;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__423_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__423;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__424_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__424;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__425_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 113, .m_capacity = 113, .m_length = 112, .m_data = "sigma[unembed]: ms(change of unembed = W (F(s + k ds) - F(s)) through the update of ln_f) at step 1, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__425 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__425_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__426_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__199_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__426 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__426_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__427_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__426_value),((lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__199_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__427 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__427_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__428_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__428;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__429_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__429;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__430_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__430;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__431_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__431;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__432_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__432;
static const lean_string_object lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__433_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 47, .m_capacity = 47, .m_length = 46, .m_data = "alpha[scores]: ms(scores) at init, lower bound"};
static const lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__433 = (const lean_object*)&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__433_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__434_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__434;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__435_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__435;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__436_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__436;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__437_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__437;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__438_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__438;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__439_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__439;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__440_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__440;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__441_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__441;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__442_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__442;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__443_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__443;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__444_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__444;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__445_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__445;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__446_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__446;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__447_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__447;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__448_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__448;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__449_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__449;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__450_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__450;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__451_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__451;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__452_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__452;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__453_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__453;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__454_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__454;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__455_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__455;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__456_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__456;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__457_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__457;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__458_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__458;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__459_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__459;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__460_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__460;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__461_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__461;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__462_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__462;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__463_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__463;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__464_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__464;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__465_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__465;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__466_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__466;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__467_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__467;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__468_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__468;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__469_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__469;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__470_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__470;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__471_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__471;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__472_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__472;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate;
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42(void){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; 
v___x_85_ = lean_unsigned_to_nat(1u);
v___x_86_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_85_);
return v___x_86_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43(void){
_start:
{
lean_object* v___x_87_; lean_object* v___x_88_; 
v___x_87_ = lean_unsigned_to_nat(2u);
v___x_88_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_87_);
return v___x_88_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__44(void){
_start:
{
lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; 
v___x_89_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43);
v___x_90_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_91_ = l_Rat_div(v___x_90_, v___x_89_);
return v___x_91_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45(void){
_start:
{
lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; 
v___x_92_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43);
v___x_93_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__44);
v___x_94_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_94_, 0, v___x_93_);
lean_ctor_set(v___x_94_, 1, v___x_92_);
return v___x_94_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__46(void){
_start:
{
lean_object* v___x_95_; lean_object* v___x_96_; 
v___x_95_ = lean_unsigned_to_nat(0u);
v___x_96_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_95_);
return v___x_96_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__47(void){
_start:
{
lean_object* v___x_97_; lean_object* v___x_98_; 
v___x_97_ = lean_cstr_to_nat("1000000000000");
v___x_98_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_97_);
return v___x_98_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__48(void){
_start:
{
lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___x_99_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__47, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__47_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__47);
v___x_100_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_101_ = l_Rat_div(v___x_100_, v___x_99_);
return v___x_101_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__49(void){
_start:
{
lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; 
v___x_102_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__48, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__48_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__48);
v___x_103_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__46, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__46_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__46);
v___x_104_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_104_, 0, v___x_103_);
lean_ctor_set(v___x_104_, 1, v___x_102_);
return v___x_104_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__50(void){
_start:
{
lean_object* v___x_105_; lean_object* v___x_106_; 
v___x_105_ = lean_unsigned_to_nat(1024u);
v___x_106_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_105_);
return v___x_106_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__51(void){
_start:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_107_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__50, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__50_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__50);
v___x_108_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_109_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_109_, 0, v___x_108_);
lean_ctor_set(v___x_109_, 1, v___x_107_);
return v___x_109_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__52(void){
_start:
{
lean_object* v___x_110_; lean_object* v___x_111_; 
v___x_110_ = lean_unsigned_to_nat(65536u);
v___x_111_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_110_);
return v___x_111_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__53(void){
_start:
{
lean_object* v___x_112_; lean_object* v___x_113_; lean_object* v___x_114_; 
v___x_112_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__52, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__52_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__52);
v___x_113_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__43);
v___x_114_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_114_, 0, v___x_113_);
lean_ctor_set(v___x_114_, 1, v___x_112_);
return v___x_114_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__54(void){
_start:
{
lean_object* v___x_115_; lean_object* v___x_116_; 
v___x_115_ = lean_unsigned_to_nat(10000u);
v___x_116_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_115_);
return v___x_116_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__55(void){
_start:
{
lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; 
v___x_117_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__54, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__54_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__54);
v___x_118_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_119_ = l_Rat_div(v___x_118_, v___x_117_);
return v___x_119_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__56(void){
_start:
{
lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_120_ = lean_unsigned_to_nat(10u);
v___x_121_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_120_);
return v___x_121_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__57(void){
_start:
{
lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; 
v___x_122_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__56, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__56_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__56);
v___x_123_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__55, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__55_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__55);
v___x_124_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_124_, 0, v___x_123_);
lean_ctor_set(v___x_124_, 1, v___x_122_);
return v___x_124_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58(void){
_start:
{
lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_125_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__52, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__52_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__52);
v___x_126_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_127_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_127_, 0, v___x_126_);
lean_ctor_set(v___x_127_, 1, v___x_125_);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__59(void){
_start:
{
lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; 
v___x_128_ = lean_box(0);
v___x_129_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58);
v___x_130_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_130_, 0, v___x_129_);
lean_ctor_set(v___x_130_, 1, v___x_128_);
return v___x_130_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__60(void){
_start:
{
lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; 
v___x_131_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__59, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__59_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__59);
v___x_132_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_133_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_133_, 0, v___x_132_);
lean_ctor_set(v___x_133_, 1, v___x_131_);
return v___x_133_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__61(void){
_start:
{
lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; 
v___x_134_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__60, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__60_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__60);
v___x_135_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_136_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_136_, 0, v___x_135_);
lean_ctor_set(v___x_136_, 1, v___x_134_);
return v___x_136_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__62(void){
_start:
{
lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; 
v___x_137_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__61, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__61_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__61);
v___x_138_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58);
v___x_139_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_139_, 0, v___x_138_);
lean_ctor_set(v___x_139_, 1, v___x_137_);
return v___x_139_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__63(void){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; 
v___x_140_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__62, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__62_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__62);
v___x_141_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_142_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_142_, 0, v___x_141_);
lean_ctor_set(v___x_142_, 1, v___x_140_);
return v___x_142_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__64(void){
_start:
{
lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; 
v___x_143_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__63, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__63_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__63);
v___x_144_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58);
v___x_145_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_145_, 0, v___x_144_);
lean_ctor_set(v___x_145_, 1, v___x_143_);
return v___x_145_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__65(void){
_start:
{
lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; 
v___x_146_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__64, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__64_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__64);
v___x_147_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__58);
v___x_148_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_148_, 0, v___x_147_);
lean_ctor_set(v___x_148_, 1, v___x_146_);
return v___x_148_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__66(void){
_start:
{
lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_149_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__65, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__65_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__65);
v___x_150_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_151_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_151_, 0, v___x_150_);
lean_ctor_set(v___x_151_, 1, v___x_149_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__67(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; 
v___x_152_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__66, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__66_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__66);
v___x_153_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__57, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__57_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__57);
v___x_154_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_154_, 0, v___x_153_);
lean_ctor_set(v___x_154_, 1, v___x_152_);
return v___x_154_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__68(void){
_start:
{
lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; 
v___x_155_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__67, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__67_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__67);
v___x_156_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__53, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__53_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__53);
v___x_157_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_157_, 0, v___x_156_);
lean_ctor_set(v___x_157_, 1, v___x_155_);
return v___x_157_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__69(void){
_start:
{
lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; 
v___x_158_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__68, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__68_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__68);
v___x_159_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_160_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_160_, 0, v___x_159_);
lean_ctor_set(v___x_160_, 1, v___x_158_);
return v___x_160_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__70(void){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; 
v___x_161_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__69, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__69_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__69);
v___x_162_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_163_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_163_, 0, v___x_162_);
lean_ctor_set(v___x_163_, 1, v___x_161_);
return v___x_163_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__71(void){
_start:
{
lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_164_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__70, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__70_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__70);
v___x_165_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_166_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_166_, 0, v___x_165_);
lean_ctor_set(v___x_166_, 1, v___x_164_);
return v___x_166_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__72(void){
_start:
{
lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___x_169_; 
v___x_167_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__71, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__71_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__71);
v___x_168_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_169_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_169_, 0, v___x_168_);
lean_ctor_set(v___x_169_, 1, v___x_167_);
return v___x_169_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__73(void){
_start:
{
lean_object* v___x_170_; lean_object* v___x_171_; lean_object* v___x_172_; 
v___x_170_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__72, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__72_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__72);
v___x_171_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_172_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_172_, 0, v___x_171_);
lean_ctor_set(v___x_172_, 1, v___x_170_);
return v___x_172_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__74(void){
_start:
{
lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; 
v___x_173_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__73, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__73_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__73);
v___x_174_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__51, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__51_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__51);
v___x_175_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_175_, 0, v___x_174_);
lean_ctor_set(v___x_175_, 1, v___x_173_);
return v___x_175_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__75(void){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; 
v___x_176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__74, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__74_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__74);
v___x_177_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_178_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_178_, 0, v___x_177_);
lean_ctor_set(v___x_178_, 1, v___x_176_);
return v___x_178_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__76(void){
_start:
{
lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; 
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__75, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__75_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__75);
v___x_180_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_181_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_181_, 0, v___x_180_);
lean_ctor_set(v___x_181_, 1, v___x_179_);
return v___x_181_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__77(void){
_start:
{
lean_object* v___x_182_; lean_object* v___x_183_; lean_object* v___x_184_; 
v___x_182_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__76, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__76_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__76);
v___x_183_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_184_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_184_, 0, v___x_183_);
lean_ctor_set(v___x_184_, 1, v___x_182_);
return v___x_184_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__78(void){
_start:
{
lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; 
v___x_185_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__77, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__77_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__77);
v___x_186_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__49, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__49_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__49);
v___x_187_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_187_, 0, v___x_186_);
lean_ctor_set(v___x_187_, 1, v___x_185_);
return v___x_187_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__79(void){
_start:
{
lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; 
v___x_188_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__78, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__78_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__78);
v___x_189_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__45);
v___x_190_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_190_, 0, v___x_189_);
lean_ctor_set(v___x_190_, 1, v___x_188_);
return v___x_190_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83(void){
_start:
{
lean_object* v___x_196_; lean_object* v___x_197_; 
v___x_196_ = lean_unsigned_to_nat(4u);
v___x_197_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_196_);
return v___x_197_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__84(void){
_start:
{
lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; 
v___x_198_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83);
v___x_199_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_200_ = l_Rat_div(v___x_199_, v___x_198_);
return v___x_200_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__85(void){
_start:
{
lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___x_203_; 
v___x_201_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83);
v___x_202_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__84, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__84_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__84);
v___x_203_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_203_, 0, v___x_202_);
lean_ctor_set(v___x_203_, 1, v___x_201_);
return v___x_203_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__86(void){
_start:
{
lean_object* v___x_204_; lean_object* v___x_205_; lean_object* v___x_206_; lean_object* v___x_207_; 
v___x_204_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__85, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__85_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__85);
v___x_205_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__82));
v___x_206_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__80));
v___x_207_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_207_, 0, v___x_206_);
lean_ctor_set(v___x_207_, 1, v___x_205_);
lean_ctor_set(v___x_207_, 2, v___x_204_);
return v___x_207_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88(void){
_start:
{
lean_object* v___x_209_; lean_object* v___x_210_; 
v___x_209_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_210_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_210_, 0, v___x_209_);
return v___x_210_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__89(void){
_start:
{
lean_object* v___x_211_; lean_object* v___x_212_; 
v___x_211_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_212_ = l_Rat_neg(v___x_211_);
return v___x_212_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__90(void){
_start:
{
lean_object* v___x_213_; lean_object* v___x_214_; 
v___x_213_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__89, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__89_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__89);
v___x_214_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_214_, 0, v___x_213_);
return v___x_214_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__94(void){
_start:
{
lean_object* v___x_222_; lean_object* v___x_223_; lean_object* v___x_224_; 
v___x_222_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__93));
v___x_223_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__90, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__90_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__90);
v___x_224_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_224_, 0, v___x_223_);
lean_ctor_set(v___x_224_, 1, v___x_222_);
return v___x_224_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__95(void){
_start:
{
lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_227_; 
v___x_225_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__91));
v___x_226_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__94);
v___x_227_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_227_, 0, v___x_226_);
lean_ctor_set(v___x_227_, 1, v___x_225_);
return v___x_227_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96(void){
_start:
{
lean_object* v___x_228_; lean_object* v___x_229_; lean_object* v___x_230_; 
v___x_228_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__95, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__95_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__95);
v___x_229_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88);
v___x_230_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_230_, 0, v___x_229_);
lean_ctor_set(v___x_230_, 1, v___x_228_);
return v___x_230_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99(void){
_start:
{
lean_object* v___x_235_; lean_object* v___x_236_; lean_object* v___x_237_; 
v___x_235_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__98));
v___x_236_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96);
v___x_237_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_237_, 0, v___x_236_);
lean_ctor_set(v___x_237_, 1, v___x_235_);
return v___x_237_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__100(void){
_start:
{
lean_object* v___x_238_; lean_object* v___x_239_; 
v___x_238_ = lean_unsigned_to_nat(249999u);
v___x_239_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_238_);
return v___x_239_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__101(void){
_start:
{
lean_object* v___x_240_; lean_object* v___x_241_; 
v___x_240_ = lean_unsigned_to_nat(1000000u);
v___x_241_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_240_);
return v___x_241_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__102(void){
_start:
{
lean_object* v___x_242_; lean_object* v___x_243_; lean_object* v___x_244_; 
v___x_242_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__101, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__101_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__101);
v___x_243_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__100, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__100_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__100);
v___x_244_ = l_Rat_div(v___x_243_, v___x_242_);
return v___x_244_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103(void){
_start:
{
lean_object* v___x_245_; lean_object* v___x_246_; lean_object* v___x_247_; 
v___x_245_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__83);
v___x_246_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__102, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__102_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__102);
v___x_247_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_247_, 0, v___x_246_);
lean_ctor_set(v___x_247_, 1, v___x_245_);
return v___x_247_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__104(void){
_start:
{
lean_object* v___x_248_; lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_251_; 
v___x_248_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103);
v___x_249_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99);
v___x_250_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__87));
v___x_251_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_251_, 0, v___x_250_);
lean_ctor_set(v___x_251_, 1, v___x_249_);
lean_ctor_set(v___x_251_, 2, v___x_248_);
return v___x_251_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__108(void){
_start:
{
lean_object* v___x_257_; lean_object* v___x_258_; lean_object* v___x_259_; 
v___x_257_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__107));
v___x_258_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99);
v___x_259_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_259_, 0, v___x_258_);
lean_ctor_set(v___x_259_, 1, v___x_257_);
return v___x_259_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__109(void){
_start:
{
lean_object* v___x_260_; lean_object* v___x_261_; 
v___x_260_ = lean_unsigned_to_nat(624999u);
v___x_261_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_260_);
return v___x_261_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__110(void){
_start:
{
lean_object* v___x_262_; lean_object* v___x_263_; 
v___x_262_ = lean_unsigned_to_nat(10000000u);
v___x_263_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_262_);
return v___x_263_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__111(void){
_start:
{
lean_object* v___x_264_; lean_object* v___x_265_; lean_object* v___x_266_; 
v___x_264_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__110, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__110_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__110);
v___x_265_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__109, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__109_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__109);
v___x_266_ = l_Rat_div(v___x_265_, v___x_264_);
return v___x_266_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112(void){
_start:
{
lean_object* v___x_267_; lean_object* v___x_268_; 
v___x_267_ = lean_unsigned_to_nat(16u);
v___x_268_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_267_);
return v___x_268_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113(void){
_start:
{
lean_object* v___x_269_; lean_object* v___x_270_; lean_object* v___x_271_; 
v___x_269_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112);
v___x_270_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__111, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__111_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__111);
v___x_271_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_271_, 0, v___x_270_);
lean_ctor_set(v___x_271_, 1, v___x_269_);
return v___x_271_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__114(void){
_start:
{
lean_object* v___x_272_; lean_object* v___x_273_; lean_object* v___x_274_; lean_object* v___x_275_; 
v___x_272_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113);
v___x_273_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__108, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__108_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__108);
v___x_274_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__105));
v___x_275_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_275_, 0, v___x_274_);
lean_ctor_set(v___x_275_, 1, v___x_273_);
lean_ctor_set(v___x_275_, 2, v___x_272_);
return v___x_275_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__118(void){
_start:
{
lean_object* v___x_281_; lean_object* v___x_282_; lean_object* v___x_283_; 
v___x_281_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__117));
v___x_282_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99);
v___x_283_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_283_, 0, v___x_282_);
lean_ctor_set(v___x_283_, 1, v___x_281_);
return v___x_283_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__119(void){
_start:
{
lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; 
v___x_284_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113);
v___x_285_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__118, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__118_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__118);
v___x_286_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__115));
v___x_287_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_287_, 0, v___x_286_);
lean_ctor_set(v___x_287_, 1, v___x_285_);
lean_ctor_set(v___x_287_, 2, v___x_284_);
return v___x_287_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__130(void){
_start:
{
lean_object* v___x_311_; lean_object* v___x_312_; 
v___x_311_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__44, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__44_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__44);
v___x_312_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_312_, 0, v___x_311_);
return v___x_312_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__131(void){
_start:
{
lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; 
v___x_313_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__121));
v___x_314_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__130, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__130_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__130);
v___x_315_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_315_, 0, v___x_314_);
lean_ctor_set(v___x_315_, 1, v___x_313_);
return v___x_315_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__134(void){
_start:
{
lean_object* v___x_320_; lean_object* v___x_321_; lean_object* v___x_322_; 
v___x_320_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__133));
v___x_321_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__131, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__131_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__131);
v___x_322_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_322_, 0, v___x_321_);
lean_ctor_set(v___x_322_, 1, v___x_320_);
return v___x_322_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__137(void){
_start:
{
lean_object* v___x_327_; lean_object* v___x_328_; lean_object* v___x_329_; 
v___x_327_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__136));
v___x_328_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__134, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__134_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__134);
v___x_329_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_329_, 0, v___x_328_);
lean_ctor_set(v___x_329_, 1, v___x_327_);
return v___x_329_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__140(void){
_start:
{
lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; 
v___x_334_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__139));
v___x_335_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__137, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__137_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__137);
v___x_336_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_336_, 0, v___x_335_);
lean_ctor_set(v___x_336_, 1, v___x_334_);
return v___x_336_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__141(void){
_start:
{
lean_object* v___x_337_; lean_object* v___x_338_; lean_object* v___x_339_; 
v___x_337_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__140, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__140_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__140);
v___x_338_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__129));
v___x_339_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_339_, 0, v___x_338_);
lean_ctor_set(v___x_339_, 1, v___x_337_);
return v___x_339_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__144(void){
_start:
{
lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; 
v___x_346_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__143));
v___x_347_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__141, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__141_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__141);
v___x_348_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_348_, 0, v___x_347_);
lean_ctor_set(v___x_348_, 1, v___x_346_);
return v___x_348_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__145(void){
_start:
{
lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; 
v___x_349_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__133));
v___x_350_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__130, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__130_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__130);
v___x_351_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_351_, 0, v___x_350_);
lean_ctor_set(v___x_351_, 1, v___x_349_);
return v___x_351_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__146(void){
_start:
{
lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; 
v___x_352_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__136));
v___x_353_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__145, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__145_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__145);
v___x_354_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_354_, 0, v___x_353_);
lean_ctor_set(v___x_354_, 1, v___x_352_);
return v___x_354_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__147(void){
_start:
{
lean_object* v___x_355_; lean_object* v___x_356_; lean_object* v___x_357_; 
v___x_355_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__139));
v___x_356_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__146, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__146_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__146);
v___x_357_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_357_, 0, v___x_356_);
lean_ctor_set(v___x_357_, 1, v___x_355_);
return v___x_357_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__148(void){
_start:
{
lean_object* v___x_358_; lean_object* v___x_359_; lean_object* v___x_360_; 
v___x_358_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__147, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__147_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__147);
v___x_359_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__144, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__144_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__144);
v___x_360_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_360_, 0, v___x_359_);
lean_ctor_set(v___x_360_, 1, v___x_358_);
return v___x_360_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__149(void){
_start:
{
lean_object* v___x_361_; lean_object* v___x_362_; lean_object* v___x_363_; 
v___x_361_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__91));
v___x_362_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__148, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__148_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__148);
v___x_363_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_363_, 0, v___x_362_);
lean_ctor_set(v___x_363_, 1, v___x_361_);
return v___x_363_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__150(void){
_start:
{
lean_object* v___x_364_; lean_object* v___x_365_; 
v___x_364_ = lean_unsigned_to_nat(544862367u);
v___x_365_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_364_);
return v___x_365_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151(void){
_start:
{
lean_object* v___x_366_; lean_object* v___x_367_; 
v___x_366_ = lean_unsigned_to_nat(1000000000u);
v___x_367_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_366_);
return v___x_367_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__152(void){
_start:
{
lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; 
v___x_368_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151);
v___x_369_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__150, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__150_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__150);
v___x_370_ = l_Rat_div(v___x_369_, v___x_368_);
return v___x_370_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__153(void){
_start:
{
lean_object* v___x_371_; lean_object* v___x_372_; 
v___x_371_ = lean_unsigned_to_nat(313694119u);
v___x_372_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_371_);
return v___x_372_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__154(void){
_start:
{
lean_object* v___x_373_; lean_object* v___x_374_; lean_object* v___x_375_; 
v___x_373_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__101, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__101_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__101);
v___x_374_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__153, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__153_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__153);
v___x_375_ = l_Rat_div(v___x_374_, v___x_373_);
return v___x_375_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__155(void){
_start:
{
lean_object* v___x_376_; lean_object* v___x_377_; lean_object* v___x_378_; 
v___x_376_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__154, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__154_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__154);
v___x_377_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__152, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__152_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__152);
v___x_378_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_378_, 0, v___x_377_);
lean_ctor_set(v___x_378_, 1, v___x_376_);
return v___x_378_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__156(void){
_start:
{
lean_object* v___x_379_; lean_object* v___x_380_; lean_object* v___x_381_; lean_object* v___x_382_; 
v___x_379_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__155, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__155_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__155);
v___x_380_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__149, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__149_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__149);
v___x_381_ = lean_box(0);
v___x_382_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_382_, 0, v___x_381_);
lean_ctor_set(v___x_382_, 1, v___x_380_);
lean_ctor_set(v___x_382_, 2, v___x_379_);
return v___x_382_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__157(void){
_start:
{
lean_object* v___x_383_; lean_object* v___x_384_; 
v___x_383_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__156, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__156_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__156);
v___x_384_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_384_, 0, v___x_383_);
return v___x_384_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__158(void){
_start:
{
lean_object* v___x_385_; lean_object* v___x_386_; 
v___x_385_ = lean_unsigned_to_nat(13u);
v___x_386_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_385_);
return v___x_386_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__159(void){
_start:
{
lean_object* v___x_387_; lean_object* v___x_388_; 
v___x_387_ = lean_cstr_to_nat("4294967296");
v___x_388_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_387_);
return v___x_388_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__160(void){
_start:
{
lean_object* v___x_389_; lean_object* v___x_390_; lean_object* v___x_391_; 
v___x_389_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__159, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__159_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__159);
v___x_390_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__158, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__158_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__158);
v___x_391_ = l_Rat_div(v___x_390_, v___x_389_);
return v___x_391_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__161(void){
_start:
{
lean_object* v___x_392_; lean_object* v___x_393_; 
v___x_392_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__160, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__160_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__160);
v___x_393_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_393_, 0, v___x_392_);
return v___x_393_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__162(void){
_start:
{
lean_object* v___x_394_; lean_object* v___x_395_; 
v___x_394_ = lean_unsigned_to_nat(550163463u);
v___x_395_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_394_);
return v___x_395_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__163(void){
_start:
{
lean_object* v___x_396_; lean_object* v___x_397_; 
v___x_396_ = lean_cstr_to_nat("10000000000000");
v___x_397_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_396_);
return v___x_397_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__164(void){
_start:
{
lean_object* v___x_398_; lean_object* v___x_399_; lean_object* v___x_400_; 
v___x_398_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__163, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__163_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__163);
v___x_399_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__162, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__162_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__162);
v___x_400_ = l_Rat_div(v___x_399_, v___x_398_);
return v___x_400_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__165(void){
_start:
{
lean_object* v___x_401_; lean_object* v___x_402_; 
v___x_401_ = lean_unsigned_to_nat(68770433u);
v___x_402_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_401_);
return v___x_402_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__166(void){
_start:
{
lean_object* v___x_403_; lean_object* v___x_404_; 
v___x_403_ = lean_cstr_to_nat("1250000000000");
v___x_404_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_403_);
return v___x_404_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__167(void){
_start:
{
lean_object* v___x_405_; lean_object* v___x_406_; lean_object* v___x_407_; 
v___x_405_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__166, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__166_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__166);
v___x_406_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__165, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__165_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__165);
v___x_407_ = l_Rat_div(v___x_406_, v___x_405_);
return v___x_407_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__168(void){
_start:
{
lean_object* v___x_408_; lean_object* v___x_409_; lean_object* v___x_410_; 
v___x_408_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__167, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__167_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__167);
v___x_409_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__164, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__164_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__164);
v___x_410_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_410_, 0, v___x_409_);
lean_ctor_set(v___x_410_, 1, v___x_408_);
return v___x_410_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__169(void){
_start:
{
lean_object* v___x_411_; lean_object* v___x_412_; lean_object* v___x_413_; lean_object* v___x_414_; 
v___x_411_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__168, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__168_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__168);
v___x_412_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__161, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__161_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__161);
v___x_413_ = lean_box(0);
v___x_414_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_414_, 0, v___x_413_);
lean_ctor_set(v___x_414_, 1, v___x_412_);
lean_ctor_set(v___x_414_, 2, v___x_411_);
return v___x_414_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__170(void){
_start:
{
lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_417_; 
v___x_415_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__169, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__169_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__169);
v___x_416_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__94, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__94_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__94);
v___x_417_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_417_, 0, v___x_416_);
lean_ctor_set(v___x_417_, 1, v___x_415_);
return v___x_417_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__171(void){
_start:
{
lean_object* v___x_418_; lean_object* v___x_419_; lean_object* v___x_420_; 
v___x_418_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__132));
v___x_419_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__170, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__170_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__170);
v___x_420_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_420_, 0, v___x_419_);
lean_ctor_set(v___x_420_, 1, v___x_418_);
return v___x_420_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__172(void){
_start:
{
lean_object* v___x_421_; lean_object* v___x_422_; lean_object* v___x_423_; 
v___x_421_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__135));
v___x_422_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__171, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__171_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__171);
v___x_423_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_423_, 0, v___x_422_);
lean_ctor_set(v___x_423_, 1, v___x_421_);
return v___x_423_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__173(void){
_start:
{
lean_object* v___x_424_; lean_object* v___x_425_; lean_object* v___x_426_; 
v___x_424_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__138));
v___x_425_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__172, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__172_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__172);
v___x_426_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_426_, 0, v___x_425_);
lean_ctor_set(v___x_426_, 1, v___x_424_);
return v___x_426_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__174(void){
_start:
{
lean_object* v___x_427_; lean_object* v___x_428_; lean_object* v___x_429_; 
v___x_427_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__173, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__173_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__173);
v___x_428_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__157, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__157_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__157);
v___x_429_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_429_, 0, v___x_428_);
lean_ctor_set(v___x_429_, 1, v___x_427_);
return v___x_429_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__175(void){
_start:
{
lean_object* v___x_430_; lean_object* v___x_431_; 
v___x_430_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__174, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__174_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__174);
v___x_431_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_431_, 0, v___x_430_);
lean_ctor_set(v___x_431_, 1, v___x_430_);
return v___x_431_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176(void){
_start:
{
lean_object* v___x_432_; lean_object* v___x_433_; 
v___x_432_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96);
v___x_433_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_433_, 0, v___x_432_);
lean_ctor_set(v___x_433_, 1, v___x_432_);
return v___x_433_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__177(void){
_start:
{
lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; 
v___x_434_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176);
v___x_435_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__175, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__175_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__175);
v___x_436_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_436_, 0, v___x_435_);
lean_ctor_set(v___x_436_, 1, v___x_434_);
return v___x_436_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181(void){
_start:
{
lean_object* v___x_443_; lean_object* v___x_444_; lean_object* v___x_445_; 
v___x_443_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__180));
v___x_444_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88);
v___x_445_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_445_, 0, v___x_444_);
lean_ctor_set(v___x_445_, 1, v___x_443_);
return v___x_445_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__182(void){
_start:
{
lean_object* v___x_446_; lean_object* v___x_447_; lean_object* v___x_448_; 
v___x_446_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181);
v___x_447_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__177, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__177_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__177);
v___x_448_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_448_, 0, v___x_447_);
lean_ctor_set(v___x_448_, 1, v___x_446_);
return v___x_448_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__185(void){
_start:
{
lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; 
v___x_453_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__184));
v___x_454_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__182, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__182_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__182);
v___x_455_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_455_, 0, v___x_454_);
lean_ctor_set(v___x_455_, 1, v___x_453_);
return v___x_455_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__188(void){
_start:
{
lean_object* v___x_462_; lean_object* v___x_463_; lean_object* v___x_464_; 
v___x_462_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__187));
v___x_463_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__185, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__185_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__185);
v___x_464_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_464_, 0, v___x_463_);
lean_ctor_set(v___x_464_, 1, v___x_462_);
return v___x_464_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__191(void){
_start:
{
lean_object* v___x_469_; lean_object* v___x_470_; lean_object* v___x_471_; 
v___x_469_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__190));
v___x_470_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__188, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__188_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__188);
v___x_471_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_471_, 0, v___x_470_);
lean_ctor_set(v___x_471_, 1, v___x_469_);
return v___x_471_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__195(void){
_start:
{
lean_object* v___x_478_; lean_object* v___x_479_; lean_object* v___x_480_; 
v___x_478_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__194));
v___x_479_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__191, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__191_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__191);
v___x_480_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_480_, 0, v___x_479_);
lean_ctor_set(v___x_480_, 1, v___x_478_);
return v___x_480_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__197(void){
_start:
{
lean_object* v___x_483_; lean_object* v___x_484_; lean_object* v___x_485_; 
v___x_483_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__196));
v___x_484_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__195, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__195_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__195);
v___x_485_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_485_, 0, v___x_484_);
lean_ctor_set(v___x_485_, 1, v___x_483_);
return v___x_485_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__198(void){
_start:
{
lean_object* v___x_486_; lean_object* v___x_487_; lean_object* v___x_488_; 
v___x_486_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__124));
v___x_487_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__197, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__197_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__197);
v___x_488_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_488_, 0, v___x_487_);
lean_ctor_set(v___x_488_, 1, v___x_486_);
return v___x_488_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__201(void){
_start:
{
lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; 
v___x_493_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200));
v___x_494_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__198, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__198_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__198);
v___x_495_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_495_, 0, v___x_494_);
lean_ctor_set(v___x_495_, 1, v___x_493_);
return v___x_495_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__202(void){
_start:
{
lean_object* v___x_496_; lean_object* v___x_497_; 
v___x_496_ = lean_unsigned_to_nat(231599u);
v___x_497_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_496_);
return v___x_497_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__203(void){
_start:
{
lean_object* v___x_498_; 
v___x_498_ = lean_cstr_to_nat("100000000000000000000000000000000");
return v___x_498_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__204(void){
_start:
{
lean_object* v___x_499_; lean_object* v___x_500_; 
v___x_499_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__203, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__203_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__203);
v___x_500_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_499_);
return v___x_500_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__205(void){
_start:
{
lean_object* v___x_501_; lean_object* v___x_502_; lean_object* v___x_503_; 
v___x_501_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__204, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__204_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__204);
v___x_502_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__202, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__202_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__202);
v___x_503_ = l_Rat_div(v___x_502_, v___x_501_);
return v___x_503_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__206(void){
_start:
{
lean_object* v___x_504_; lean_object* v___x_505_; 
v___x_504_ = lean_cstr_to_nat("22604800000");
v___x_505_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_504_);
return v___x_505_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__207(void){
_start:
{
lean_object* v___x_506_; lean_object* v___x_507_; lean_object* v___x_508_; 
v___x_506_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__206, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__206_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__206);
v___x_507_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__205, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__205_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__205);
v___x_508_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_508_, 0, v___x_507_);
lean_ctor_set(v___x_508_, 1, v___x_506_);
return v___x_508_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__208(void){
_start:
{
lean_object* v___x_509_; lean_object* v___x_510_; lean_object* v___x_511_; lean_object* v___x_512_; 
v___x_509_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__207, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__207_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__207);
v___x_510_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__201, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__201_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__201);
v___x_511_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__120));
v___x_512_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_512_, 0, v___x_511_);
lean_ctor_set(v___x_512_, 1, v___x_510_);
lean_ctor_set(v___x_512_, 2, v___x_509_);
return v___x_512_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__210(void){
_start:
{
lean_object* v___x_514_; lean_object* v___x_515_; 
v___x_514_ = lean_unsigned_to_nat(707106781u);
v___x_515_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_514_);
return v___x_515_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__211(void){
_start:
{
lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; 
v___x_516_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151);
v___x_517_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__210, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__210_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__210);
v___x_518_ = l_Rat_div(v___x_517_, v___x_516_);
return v___x_518_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__212(void){
_start:
{
lean_object* v___x_519_; lean_object* v___x_520_; 
v___x_519_ = lean_unsigned_to_nat(999992371u);
v___x_520_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_519_);
return v___x_520_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__213(void){
_start:
{
lean_object* v___x_521_; lean_object* v___x_522_; lean_object* v___x_523_; 
v___x_521_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__151);
v___x_522_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__212, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__212_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__212);
v___x_523_ = l_Rat_div(v___x_522_, v___x_521_);
return v___x_523_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__214(void){
_start:
{
lean_object* v___x_524_; lean_object* v___x_525_; lean_object* v___x_526_; 
v___x_524_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__213, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__213_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__213);
v___x_525_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__211, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__211_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__211);
v___x_526_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_526_, 0, v___x_525_);
lean_ctor_set(v___x_526_, 1, v___x_524_);
return v___x_526_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__215(void){
_start:
{
lean_object* v___x_527_; lean_object* v___x_528_; lean_object* v___x_529_; lean_object* v___x_530_; 
v___x_527_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__214, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__214_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__214);
v___x_528_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181);
v___x_529_ = lean_box(0);
v___x_530_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_530_, 0, v___x_529_);
lean_ctor_set(v___x_530_, 1, v___x_528_);
lean_ctor_set(v___x_530_, 2, v___x_527_);
return v___x_530_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__216(void){
_start:
{
lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; 
v___x_531_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__215, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__215_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__215);
v___x_532_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__174, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__174_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__174);
v___x_533_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_533_, 0, v___x_532_);
lean_ctor_set(v___x_533_, 1, v___x_531_);
return v___x_533_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__217(void){
_start:
{
lean_object* v___x_534_; lean_object* v___x_535_; lean_object* v___x_536_; 
v___x_534_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__189));
v___x_535_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__216, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__216_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__216);
v___x_536_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_536_, 0, v___x_535_);
lean_ctor_set(v___x_536_, 1, v___x_534_);
return v___x_536_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__218(void){
_start:
{
lean_object* v___x_537_; lean_object* v___x_538_; 
v___x_537_ = lean_unsigned_to_nat(256u);
v___x_538_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_537_);
return v___x_538_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__219(void){
_start:
{
lean_object* v___x_539_; lean_object* v___x_540_; lean_object* v___x_541_; 
v___x_539_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__218, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__218_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__218);
v___x_540_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_541_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_541_, 0, v___x_540_);
lean_ctor_set(v___x_541_, 1, v___x_539_);
return v___x_541_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__220(void){
_start:
{
lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_544_; lean_object* v___x_545_; 
v___x_542_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__219, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__219_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__219);
v___x_543_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__196));
v___x_544_ = lean_box(0);
v___x_545_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_545_, 0, v___x_544_);
lean_ctor_set(v___x_545_, 1, v___x_543_);
lean_ctor_set(v___x_545_, 2, v___x_542_);
return v___x_545_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__221(void){
_start:
{
lean_object* v___x_546_; lean_object* v___x_547_; 
v___x_546_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__220, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__220_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__220);
v___x_547_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_547_, 0, v___x_546_);
return v___x_547_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__222(void){
_start:
{
lean_object* v___x_548_; lean_object* v___x_549_; lean_object* v___x_550_; 
v___x_548_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__221, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__221_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__221);
v___x_549_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__217, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__217_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__217);
v___x_550_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_550_, 0, v___x_549_);
lean_ctor_set(v___x_550_, 1, v___x_548_);
return v___x_550_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__223(void){
_start:
{
lean_object* v___x_551_; lean_object* v___x_552_; lean_object* v___x_553_; 
v___x_551_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__199));
v___x_552_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__222, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__222_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__222);
v___x_553_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_553_, 0, v___x_552_);
lean_ctor_set(v___x_553_, 1, v___x_551_);
return v___x_553_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__224(void){
_start:
{
lean_object* v___x_554_; lean_object* v___x_555_; 
v___x_554_ = lean_unsigned_to_nat(246399u);
v___x_555_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_554_);
return v___x_555_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__225(void){
_start:
{
lean_object* v___x_556_; lean_object* v___x_557_; 
v___x_556_ = lean_cstr_to_nat("250000000000");
v___x_557_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_556_);
return v___x_557_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__226(void){
_start:
{
lean_object* v___x_558_; lean_object* v___x_559_; lean_object* v___x_560_; 
v___x_558_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__225, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__225_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__225);
v___x_559_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__224, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__224_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__224);
v___x_560_ = l_Rat_div(v___x_559_, v___x_558_);
return v___x_560_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__227(void){
_start:
{
lean_object* v___x_561_; lean_object* v___x_562_; 
v___x_561_ = lean_unsigned_to_nat(5873u);
v___x_562_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_561_);
return v___x_562_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__228(void){
_start:
{
lean_object* v___x_563_; lean_object* v___x_564_; 
v___x_563_ = lean_unsigned_to_nat(800u);
v___x_564_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_563_);
return v___x_564_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__229(void){
_start:
{
lean_object* v___x_565_; lean_object* v___x_566_; lean_object* v___x_567_; 
v___x_565_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__228, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__228_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__228);
v___x_566_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__227, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__227_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__227);
v___x_567_ = l_Rat_div(v___x_566_, v___x_565_);
return v___x_567_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__230(void){
_start:
{
lean_object* v___x_568_; lean_object* v___x_569_; lean_object* v___x_570_; 
v___x_568_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__229, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__229_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__229);
v___x_569_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__226, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__226_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__226);
v___x_570_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_570_, 0, v___x_569_);
lean_ctor_set(v___x_570_, 1, v___x_568_);
return v___x_570_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__231(void){
_start:
{
lean_object* v___x_571_; lean_object* v___x_572_; lean_object* v___x_573_; lean_object* v___x_574_; 
v___x_571_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__230, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__230_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__230);
v___x_572_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__223, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__223_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__223);
v___x_573_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__209));
v___x_574_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_574_, 0, v___x_573_);
lean_ctor_set(v___x_574_, 1, v___x_572_);
lean_ctor_set(v___x_574_, 2, v___x_571_);
return v___x_574_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__233(void){
_start:
{
lean_object* v___x_576_; lean_object* v___x_577_; lean_object* v___x_578_; 
v___x_576_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__127));
v___x_577_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99);
v___x_578_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_578_, 0, v___x_577_);
lean_ctor_set(v___x_578_, 1, v___x_576_);
return v___x_578_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__234(void){
_start:
{
lean_object* v___x_579_; lean_object* v___x_580_; lean_object* v___x_581_; lean_object* v___x_582_; 
v___x_579_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113);
v___x_580_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__233, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__233_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__233);
v___x_581_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__232));
v___x_582_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_582_, 0, v___x_581_);
lean_ctor_set(v___x_582_, 1, v___x_580_);
lean_ctor_set(v___x_582_, 2, v___x_579_);
return v___x_582_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__236(void){
_start:
{
lean_object* v___x_584_; lean_object* v___x_585_; 
v___x_584_ = lean_unsigned_to_nat(9u);
v___x_585_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_584_);
return v___x_585_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__237(void){
_start:
{
lean_object* v___x_586_; lean_object* v___x_587_; lean_object* v___x_588_; 
v___x_586_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__56, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__56_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__56);
v___x_587_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__236, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__236_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__236);
v___x_588_ = l_Rat_div(v___x_587_, v___x_586_);
return v___x_588_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__238(void){
_start:
{
lean_object* v___x_589_; lean_object* v___x_590_; 
v___x_589_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__237, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__237_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__237);
v___x_590_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_590_, 0, v___x_589_);
return v___x_590_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__239(void){
_start:
{
lean_object* v___x_591_; lean_object* v___x_592_; 
v___x_591_ = lean_unsigned_to_nat(99999999u);
v___x_592_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_591_);
return v___x_592_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__240(void){
_start:
{
lean_object* v___x_593_; lean_object* v___x_594_; 
v___x_593_ = lean_unsigned_to_nat(100000000u);
v___x_594_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_593_);
return v___x_594_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__241(void){
_start:
{
lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; 
v___x_595_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__240, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__240_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__240);
v___x_596_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__239, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__239_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__239);
v___x_597_ = l_Rat_div(v___x_596_, v___x_595_);
return v___x_597_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__242(void){
_start:
{
lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; 
v___x_598_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_599_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__241, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__241_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__241);
v___x_600_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_600_, 0, v___x_599_);
lean_ctor_set(v___x_600_, 1, v___x_598_);
return v___x_600_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__243(void){
_start:
{
lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; 
v___x_601_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__242, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__242_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__242);
v___x_602_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96);
v___x_603_ = lean_box(0);
v___x_604_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_604_, 0, v___x_603_);
lean_ctor_set(v___x_604_, 1, v___x_602_);
lean_ctor_set(v___x_604_, 2, v___x_601_);
return v___x_604_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__244(void){
_start:
{
lean_object* v___x_605_; lean_object* v___x_606_; 
v___x_605_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__243, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__243_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__243);
v___x_606_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_606_, 0, v___x_605_);
return v___x_606_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__245(void){
_start:
{
lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; 
v___x_607_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__244, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__244_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__244);
v___x_608_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__90, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__90_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__90);
v___x_609_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_609_, 0, v___x_608_);
lean_ctor_set(v___x_609_, 1, v___x_607_);
return v___x_609_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__246(void){
_start:
{
lean_object* v___x_610_; lean_object* v___x_611_; 
v___x_610_ = lean_unsigned_to_nat(88622683u);
v___x_611_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_610_);
return v___x_611_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__247(void){
_start:
{
lean_object* v___x_612_; lean_object* v___x_613_; 
v___x_612_ = lean_unsigned_to_nat(50000000u);
v___x_613_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_612_);
return v___x_613_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__248(void){
_start:
{
lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; 
v___x_614_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__247, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__247_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__247);
v___x_615_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__246, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__246_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__246);
v___x_616_ = l_Rat_div(v___x_615_, v___x_614_);
return v___x_616_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__249(void){
_start:
{
lean_object* v___x_617_; lean_object* v___x_618_; 
v___x_617_ = lean_unsigned_to_nat(35449079u);
v___x_618_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_617_);
return v___x_618_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__250(void){
_start:
{
lean_object* v___x_619_; lean_object* v___x_620_; 
v___x_619_ = lean_unsigned_to_nat(20000000u);
v___x_620_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_619_);
return v___x_620_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__251(void){
_start:
{
lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; 
v___x_621_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__250, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__250_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__250);
v___x_622_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__249, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__249_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__249);
v___x_623_ = l_Rat_div(v___x_622_, v___x_621_);
return v___x_623_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__252(void){
_start:
{
lean_object* v___x_624_; lean_object* v___x_625_; lean_object* v___x_626_; 
v___x_624_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__251, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__251_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__251);
v___x_625_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__248, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__248_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__248);
v___x_626_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_626_, 0, v___x_625_);
lean_ctor_set(v___x_626_, 1, v___x_624_);
return v___x_626_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__253(void){
_start:
{
lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; 
v___x_627_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__252, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__252_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__252);
v___x_628_ = lean_box(6);
v___x_629_ = lean_box(0);
v___x_630_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_630_, 0, v___x_629_);
lean_ctor_set(v___x_630_, 1, v___x_628_);
lean_ctor_set(v___x_630_, 2, v___x_627_);
return v___x_630_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__254(void){
_start:
{
lean_object* v___x_631_; lean_object* v___x_632_; 
v___x_631_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__253, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__253_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__253);
v___x_632_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_632_, 0, v___x_631_);
return v___x_632_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__255(void){
_start:
{
lean_object* v___x_633_; lean_object* v___x_634_; lean_object* v___x_635_; 
v___x_633_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__254, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__254_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__254);
v___x_634_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__245, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__245_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__245);
v___x_635_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_635_, 0, v___x_634_);
lean_ctor_set(v___x_635_, 1, v___x_633_);
return v___x_635_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__256(void){
_start:
{
lean_object* v___x_636_; lean_object* v___x_637_; 
v___x_636_ = lean_unsigned_to_nat(18u);
v___x_637_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_636_);
return v___x_637_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__257(void){
_start:
{
lean_object* v___x_638_; lean_object* v___x_639_; 
v___x_638_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__256, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__256_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__256);
v___x_639_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_639_, 0, v___x_638_);
return v___x_639_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__258(void){
_start:
{
lean_object* v___x_640_; lean_object* v___x_641_; lean_object* v___x_642_; 
v___x_640_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__91));
v___x_641_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__257, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__257_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__257);
v___x_642_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_642_, 0, v___x_641_);
lean_ctor_set(v___x_642_, 1, v___x_640_);
return v___x_642_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__259(void){
_start:
{
lean_object* v___x_643_; lean_object* v___x_644_; 
v___x_643_ = lean_unsigned_to_nat(424264069u);
v___x_644_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_643_);
return v___x_644_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__260(void){
_start:
{
lean_object* v___x_645_; lean_object* v___x_646_; 
v___x_645_ = lean_cstr_to_nat("100000000000000");
v___x_646_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_645_);
return v___x_646_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__261(void){
_start:
{
lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; 
v___x_647_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__260, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__260_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__260);
v___x_648_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__259, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__259_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__259);
v___x_649_ = l_Rat_div(v___x_648_, v___x_647_);
return v___x_649_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__262(void){
_start:
{
lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; 
v___x_650_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__261, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__261_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__261);
v___x_651_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__46, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__46_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__46);
v___x_652_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_652_, 0, v___x_651_);
lean_ctor_set(v___x_652_, 1, v___x_650_);
return v___x_652_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__263(void){
_start:
{
lean_object* v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; lean_object* v___x_656_; 
v___x_653_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__262, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__262_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__262);
v___x_654_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__258, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__258_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__258);
v___x_655_ = lean_box(0);
v___x_656_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_656_, 0, v___x_655_);
lean_ctor_set(v___x_656_, 1, v___x_654_);
lean_ctor_set(v___x_656_, 2, v___x_653_);
return v___x_656_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__264(void){
_start:
{
lean_object* v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; 
v___x_657_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__263, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__263_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__263);
v___x_658_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__255, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__255_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__255);
v___x_659_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_659_, 0, v___x_658_);
lean_ctor_set(v___x_659_, 1, v___x_657_);
return v___x_659_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__266(void){
_start:
{
lean_object* v___x_662_; lean_object* v___x_663_; lean_object* v___x_664_; 
v___x_662_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__265));
v___x_663_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__264, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__264_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__264);
v___x_664_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_664_, 0, v___x_663_);
lean_ctor_set(v___x_664_, 1, v___x_662_);
return v___x_664_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__268(void){
_start:
{
lean_object* v___x_667_; lean_object* v___x_668_; lean_object* v___x_669_; lean_object* v___x_670_; 
v___x_667_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__219, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__219_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__219);
v___x_668_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__267));
v___x_669_ = lean_box(0);
v___x_670_ = lean_alloc_ctor(7, 3, 0);
lean_ctor_set(v___x_670_, 0, v___x_669_);
lean_ctor_set(v___x_670_, 1, v___x_668_);
lean_ctor_set(v___x_670_, 2, v___x_667_);
return v___x_670_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__269(void){
_start:
{
lean_object* v___x_671_; lean_object* v___x_672_; lean_object* v___x_673_; 
v___x_671_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__268, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__268_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__268);
v___x_672_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__266, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__266_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__266);
v___x_673_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_673_, 0, v___x_672_);
lean_ctor_set(v___x_673_, 1, v___x_671_);
return v___x_673_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__271(void){
_start:
{
lean_object* v___x_676_; lean_object* v___x_677_; lean_object* v___x_678_; 
v___x_676_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__270));
v___x_677_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__269, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__269_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__269);
v___x_678_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_678_, 0, v___x_677_);
lean_ctor_set(v___x_678_, 1, v___x_676_);
return v___x_678_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__272(void){
_start:
{
lean_object* v___x_679_; lean_object* v___x_680_; lean_object* v___x_681_; 
v___x_679_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__271, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__271_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__271);
v___x_680_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88);
v___x_681_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_681_, 0, v___x_680_);
lean_ctor_set(v___x_681_, 1, v___x_679_);
return v___x_681_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__273(void){
_start:
{
lean_object* v___x_682_; lean_object* v___x_683_; lean_object* v___x_684_; 
v___x_682_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__272, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__272_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__272);
v___x_683_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__238, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__238_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__238);
v___x_684_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_684_, 0, v___x_683_);
lean_ctor_set(v___x_684_, 1, v___x_682_);
return v___x_684_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__276(void){
_start:
{
lean_object* v___x_689_; lean_object* v___x_690_; lean_object* v___x_691_; 
v___x_689_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__275));
v___x_690_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__273, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__273_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__273);
v___x_691_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_691_, 0, v___x_690_);
lean_ctor_set(v___x_691_, 1, v___x_689_);
return v___x_691_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__277(void){
_start:
{
lean_object* v___x_692_; lean_object* v___x_693_; 
v___x_692_ = lean_unsigned_to_nat(3507u);
v___x_693_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_692_);
return v___x_693_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__278(void){
_start:
{
lean_object* v___x_694_; lean_object* v___x_695_; 
v___x_694_ = lean_unsigned_to_nat(15625u);
v___x_695_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_694_);
return v___x_695_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__279(void){
_start:
{
lean_object* v___x_696_; lean_object* v___x_697_; lean_object* v___x_698_; 
v___x_696_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__278, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__278_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__278);
v___x_697_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__277, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__277_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__277);
v___x_698_ = l_Rat_div(v___x_697_, v___x_696_);
return v___x_698_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__280(void){
_start:
{
lean_object* v___x_699_; lean_object* v___x_700_; 
v___x_699_ = lean_unsigned_to_nat(5u);
v___x_700_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_699_);
return v___x_700_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__281(void){
_start:
{
lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; 
v___x_701_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__280, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__280_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__280);
v___x_702_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__256, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__256_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__256);
v___x_703_ = l_Rat_div(v___x_702_, v___x_701_);
return v___x_703_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__282(void){
_start:
{
lean_object* v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; 
v___x_704_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__281, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__281_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__281);
v___x_705_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__279, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__279_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__279);
v___x_706_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_706_, 0, v___x_705_);
lean_ctor_set(v___x_706_, 1, v___x_704_);
return v___x_706_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__283(void){
_start:
{
lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; 
v___x_707_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__282, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__282_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__282);
v___x_708_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__276, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__276_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__276);
v___x_709_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__235));
v___x_710_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_710_, 0, v___x_709_);
lean_ctor_set(v___x_710_, 1, v___x_708_);
lean_ctor_set(v___x_710_, 2, v___x_707_);
return v___x_710_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__286(void){
_start:
{
lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; 
v___x_714_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__285));
v___x_715_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__269, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__269_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__269);
v___x_716_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_716_, 0, v___x_715_);
lean_ctor_set(v___x_716_, 1, v___x_714_);
return v___x_716_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__287(void){
_start:
{
lean_object* v___x_717_; lean_object* v___x_718_; lean_object* v___x_719_; 
v___x_717_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__286, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__286_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__286);
v___x_718_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__88);
v___x_719_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_719_, 0, v___x_718_);
lean_ctor_set(v___x_719_, 1, v___x_717_);
return v___x_719_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__288(void){
_start:
{
lean_object* v___x_720_; lean_object* v___x_721_; lean_object* v___x_722_; 
v___x_720_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__287, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__287_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__287);
v___x_721_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__238, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__238_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__238);
v___x_722_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_722_, 0, v___x_721_);
lean_ctor_set(v___x_722_, 1, v___x_720_);
return v___x_722_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__291(void){
_start:
{
lean_object* v___x_727_; lean_object* v___x_728_; lean_object* v___x_729_; 
v___x_727_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__290));
v___x_728_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__288, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__288_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__288);
v___x_729_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_729_, 0, v___x_728_);
lean_ctor_set(v___x_729_, 1, v___x_727_);
return v___x_729_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__292(void){
_start:
{
lean_object* v___x_730_; lean_object* v___x_731_; lean_object* v___x_732_; lean_object* v___x_733_; 
v___x_730_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__282, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__282_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__282);
v___x_731_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__291, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__291_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__291);
v___x_732_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__284));
v___x_733_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_733_, 0, v___x_732_);
lean_ctor_set(v___x_733_, 1, v___x_731_);
lean_ctor_set(v___x_733_, 2, v___x_730_);
return v___x_733_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__296(void){
_start:
{
lean_object* v___x_741_; lean_object* v___x_742_; lean_object* v___x_743_; 
v___x_741_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__295));
v___x_742_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__197, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__197_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__197);
v___x_743_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_743_, 0, v___x_742_);
lean_ctor_set(v___x_743_, 1, v___x_741_);
return v___x_743_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__297(void){
_start:
{
lean_object* v___x_744_; lean_object* v___x_745_; lean_object* v___x_746_; 
v___x_744_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200));
v___x_745_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__296, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__296_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__296);
v___x_746_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_746_, 0, v___x_745_);
lean_ctor_set(v___x_746_, 1, v___x_744_);
return v___x_746_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__298(void){
_start:
{
lean_object* v___x_747_; lean_object* v___x_748_; 
v___x_747_ = lean_unsigned_to_nat(578999u);
v___x_748_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_747_);
return v___x_748_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__299(void){
_start:
{
lean_object* v___x_749_; 
v___x_749_ = lean_cstr_to_nat("1000000000000000000000000000000000");
return v___x_749_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__300(void){
_start:
{
lean_object* v___x_750_; lean_object* v___x_751_; 
v___x_750_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__299, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__299_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__299);
v___x_751_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_750_);
return v___x_751_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__301(void){
_start:
{
lean_object* v___x_752_; lean_object* v___x_753_; lean_object* v___x_754_; 
v___x_752_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__300, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__300_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__300);
v___x_753_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__298, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__298_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__298);
v___x_754_ = l_Rat_div(v___x_753_, v___x_752_);
return v___x_754_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__302(void){
_start:
{
lean_object* v___x_755_; lean_object* v___x_756_; 
v___x_755_ = lean_cstr_to_nat("90418900000");
v___x_756_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_755_);
return v___x_756_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__303(void){
_start:
{
lean_object* v___x_757_; lean_object* v___x_758_; lean_object* v___x_759_; 
v___x_757_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__302, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__302_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__302);
v___x_758_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__301, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__301_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__301);
v___x_759_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_759_, 0, v___x_758_);
lean_ctor_set(v___x_759_, 1, v___x_757_);
return v___x_759_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__304(void){
_start:
{
lean_object* v___x_760_; lean_object* v___x_761_; lean_object* v___x_762_; lean_object* v___x_763_; 
v___x_760_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__303, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__303_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__303);
v___x_761_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__297, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__297_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__297);
v___x_762_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__293));
v___x_763_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_763_, 0, v___x_762_);
lean_ctor_set(v___x_763_, 1, v___x_761_);
lean_ctor_set(v___x_763_, 2, v___x_760_);
return v___x_763_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__306(void){
_start:
{
lean_object* v___x_765_; lean_object* v___x_766_; lean_object* v___x_767_; lean_object* v___x_768_; 
v___x_765_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__230, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__230_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__230);
v___x_766_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__223, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__223_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__223);
v___x_767_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__305));
v___x_768_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_768_, 0, v___x_767_);
lean_ctor_set(v___x_768_, 1, v___x_766_);
lean_ctor_set(v___x_768_, 2, v___x_765_);
return v___x_768_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__309(void){
_start:
{
lean_object* v___x_772_; lean_object* v___x_773_; lean_object* v___x_774_; 
v___x_772_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__308));
v___x_773_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__99);
v___x_774_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_774_, 0, v___x_773_);
lean_ctor_set(v___x_774_, 1, v___x_772_);
return v___x_774_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__310(void){
_start:
{
lean_object* v___x_775_; lean_object* v___x_776_; lean_object* v___x_777_; 
v___x_775_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__124));
v___x_776_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__309, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__309_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__309);
v___x_777_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_777_, 0, v___x_776_);
lean_ctor_set(v___x_777_, 1, v___x_775_);
return v___x_777_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__311(void){
_start:
{
lean_object* v___x_778_; lean_object* v___x_779_; lean_object* v___x_780_; 
v___x_778_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__127));
v___x_779_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__310, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__310_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__310);
v___x_780_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_780_, 0, v___x_779_);
lean_ctor_set(v___x_780_, 1, v___x_778_);
return v___x_780_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__312(void){
_start:
{
lean_object* v___x_781_; lean_object* v___x_782_; 
v___x_781_ = lean_unsigned_to_nat(119209u);
v___x_782_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_781_);
return v___x_782_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__313(void){
_start:
{
lean_object* v___x_783_; lean_object* v___x_784_; 
v___x_783_ = lean_cstr_to_nat("500000000000");
v___x_784_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_783_);
return v___x_784_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__314(void){
_start:
{
lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_787_; 
v___x_785_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__313, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__313_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__313);
v___x_786_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__312, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__312_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__312);
v___x_787_ = l_Rat_div(v___x_786_, v___x_785_);
return v___x_787_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__315(void){
_start:
{
lean_object* v___x_788_; lean_object* v___x_789_; 
v___x_788_ = lean_unsigned_to_nat(64u);
v___x_789_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_788_);
return v___x_789_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__316(void){
_start:
{
lean_object* v___x_790_; lean_object* v___x_791_; lean_object* v___x_792_; 
v___x_790_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__315, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__315_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__315);
v___x_791_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__314, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__314_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__314);
v___x_792_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_792_, 0, v___x_791_);
lean_ctor_set(v___x_792_, 1, v___x_790_);
return v___x_792_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__317(void){
_start:
{
lean_object* v___x_793_; lean_object* v___x_794_; lean_object* v___x_795_; lean_object* v___x_796_; 
v___x_793_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__316, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__316_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__316);
v___x_794_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__311, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__311_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__311);
v___x_795_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__307));
v___x_796_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_796_, 0, v___x_795_);
lean_ctor_set(v___x_796_, 1, v___x_794_);
lean_ctor_set(v___x_796_, 2, v___x_793_);
return v___x_796_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__319(void){
_start:
{
lean_object* v___x_798_; lean_object* v___x_799_; 
v___x_798_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__84, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__84_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__84);
v___x_799_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_799_, 0, v___x_798_);
return v___x_799_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__320(void){
_start:
{
lean_object* v___x_800_; lean_object* v___x_801_; 
v___x_800_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__149, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__149_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__149);
v___x_801_ = lean_alloc_ctor(5, 1, 0);
lean_ctor_set(v___x_801_, 0, v___x_800_);
return v___x_801_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__321(void){
_start:
{
lean_object* v___x_802_; lean_object* v___x_803_; lean_object* v___x_804_; 
v___x_802_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__320, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__320_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__320);
v___x_803_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__319, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__319_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__319);
v___x_804_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_804_, 0, v___x_803_);
lean_ctor_set(v___x_804_, 1, v___x_802_);
return v___x_804_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__322(void){
_start:
{
lean_object* v___x_805_; lean_object* v___x_806_; lean_object* v___x_807_; 
v___x_805_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176);
v___x_806_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__321, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__321_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__321);
v___x_807_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_807_, 0, v___x_806_);
lean_ctor_set(v___x_807_, 1, v___x_805_);
return v___x_807_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__323(void){
_start:
{
lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; 
v___x_808_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181);
v___x_809_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__322, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__322_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__322);
v___x_810_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_810_, 0, v___x_809_);
lean_ctor_set(v___x_810_, 1, v___x_808_);
return v___x_810_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__324(void){
_start:
{
lean_object* v___x_811_; lean_object* v___x_812_; lean_object* v___x_813_; 
v___x_811_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__184));
v___x_812_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__323, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__323_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__323);
v___x_813_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_813_, 0, v___x_812_);
lean_ctor_set(v___x_813_, 1, v___x_811_);
return v___x_813_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__325(void){
_start:
{
lean_object* v___x_814_; lean_object* v___x_815_; lean_object* v___x_816_; 
v___x_814_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__190));
v___x_815_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__324, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__324_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__324);
v___x_816_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_816_, 0, v___x_815_);
lean_ctor_set(v___x_816_, 1, v___x_814_);
return v___x_816_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__327(void){
_start:
{
lean_object* v___x_819_; lean_object* v___x_820_; lean_object* v___x_821_; 
v___x_819_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__326));
v___x_820_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__325, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__325_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__325);
v___x_821_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_821_, 0, v___x_820_);
lean_ctor_set(v___x_821_, 1, v___x_819_);
return v___x_821_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__328(void){
_start:
{
lean_object* v___x_822_; lean_object* v___x_823_; lean_object* v___x_824_; 
v___x_822_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__136));
v___x_823_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__327, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__327_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__327);
v___x_824_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_824_, 0, v___x_823_);
lean_ctor_set(v___x_824_, 1, v___x_822_);
return v___x_824_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__329(void){
_start:
{
lean_object* v___x_825_; lean_object* v___x_826_; lean_object* v___x_827_; 
v___x_825_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__139));
v___x_826_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__328, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__328_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__328);
v___x_827_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_827_, 0, v___x_826_);
lean_ctor_set(v___x_827_, 1, v___x_825_);
return v___x_827_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__330(void){
_start:
{
lean_object* v___x_828_; lean_object* v___x_829_; lean_object* v___x_830_; 
v___x_828_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200));
v___x_829_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__329, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__329_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__329);
v___x_830_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_830_, 0, v___x_829_);
lean_ctor_set(v___x_830_, 1, v___x_828_);
return v___x_830_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__331(void){
_start:
{
lean_object* v___x_831_; lean_object* v___x_832_; 
v___x_831_ = lean_unsigned_to_nat(378571u);
v___x_832_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_831_);
return v___x_832_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__332(void){
_start:
{
lean_object* v___x_833_; 
v___x_833_ = lean_cstr_to_nat("500000000000000000000000000");
return v___x_833_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__333(void){
_start:
{
lean_object* v___x_834_; lean_object* v___x_835_; 
v___x_834_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__332, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__332_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__332);
v___x_835_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_834_);
return v___x_835_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__334(void){
_start:
{
lean_object* v___x_836_; lean_object* v___x_837_; lean_object* v___x_838_; 
v___x_836_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__333, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__333_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__333);
v___x_837_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__331, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__331_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__331);
v___x_838_ = l_Rat_div(v___x_837_, v___x_836_);
return v___x_838_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__335(void){
_start:
{
lean_object* v___x_839_; lean_object* v___x_840_; 
v___x_839_ = lean_unsigned_to_nat(107788u);
v___x_840_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_839_);
return v___x_840_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__336(void){
_start:
{
lean_object* v___x_841_; lean_object* v___x_842_; lean_object* v___x_843_; 
v___x_841_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__280, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__280_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__280);
v___x_842_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__335, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__335_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__335);
v___x_843_ = l_Rat_div(v___x_842_, v___x_841_);
return v___x_843_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__337(void){
_start:
{
lean_object* v___x_844_; lean_object* v___x_845_; lean_object* v___x_846_; 
v___x_844_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__336, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__336_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__336);
v___x_845_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__334, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__334_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__334);
v___x_846_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_846_, 0, v___x_845_);
lean_ctor_set(v___x_846_, 1, v___x_844_);
return v___x_846_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__338(void){
_start:
{
lean_object* v___x_847_; lean_object* v___x_848_; lean_object* v___x_849_; lean_object* v___x_850_; 
v___x_847_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__337, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__337_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__337);
v___x_848_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__330, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__330_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__330);
v___x_849_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__318));
v___x_850_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_850_, 0, v___x_849_);
lean_ctor_set(v___x_850_, 1, v___x_848_);
lean_ctor_set(v___x_850_, 2, v___x_847_);
return v___x_850_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__340(void){
_start:
{
lean_object* v___x_852_; lean_object* v___x_853_; lean_object* v___x_854_; 
v___x_852_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__133));
v___x_853_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96);
v___x_854_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_854_, 0, v___x_853_);
lean_ctor_set(v___x_854_, 1, v___x_852_);
return v___x_854_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__341(void){
_start:
{
lean_object* v___x_855_; lean_object* v___x_856_; lean_object* v___x_857_; lean_object* v___x_858_; 
v___x_855_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103);
v___x_856_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__340, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__340_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__340);
v___x_857_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__339));
v___x_858_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_858_, 0, v___x_857_);
lean_ctor_set(v___x_858_, 1, v___x_856_);
lean_ctor_set(v___x_858_, 2, v___x_855_);
return v___x_858_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__345(void){
_start:
{
lean_object* v___x_866_; lean_object* v___x_867_; lean_object* v___x_868_; 
v___x_866_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__344));
v___x_867_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__325, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__325_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__325);
v___x_868_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_868_, 0, v___x_867_);
lean_ctor_set(v___x_868_, 1, v___x_866_);
return v___x_868_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__348(void){
_start:
{
lean_object* v___x_873_; lean_object* v___x_874_; lean_object* v___x_875_; 
v___x_873_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__347));
v___x_874_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__345, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__345_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__345);
v___x_875_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_875_, 0, v___x_874_);
lean_ctor_set(v___x_875_, 1, v___x_873_);
return v___x_875_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__350(void){
_start:
{
lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; 
v___x_878_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__349));
v___x_879_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__348, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__348_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__348);
v___x_880_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_880_, 0, v___x_879_);
lean_ctor_set(v___x_880_, 1, v___x_878_);
return v___x_880_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__351(void){
_start:
{
lean_object* v___x_881_; lean_object* v___x_882_; lean_object* v___x_883_; 
v___x_881_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__136));
v___x_882_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__350, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__350_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__350);
v___x_883_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_883_, 0, v___x_882_);
lean_ctor_set(v___x_883_, 1, v___x_881_);
return v___x_883_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__352(void){
_start:
{
lean_object* v___x_884_; lean_object* v___x_885_; lean_object* v___x_886_; 
v___x_884_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200));
v___x_885_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__351, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__351_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__351);
v___x_886_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_886_, 0, v___x_885_);
lean_ctor_set(v___x_886_, 1, v___x_884_);
return v___x_886_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__353(void){
_start:
{
lean_object* v___x_887_; lean_object* v___x_888_; 
v___x_887_ = lean_unsigned_to_nat(37857u);
v___x_888_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_887_);
return v___x_888_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__354(void){
_start:
{
lean_object* v___x_889_; 
v___x_889_ = lean_cstr_to_nat("200000000000000000000000000");
return v___x_889_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__355(void){
_start:
{
lean_object* v___x_890_; lean_object* v___x_891_; 
v___x_890_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__354, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__354_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__354);
v___x_891_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_890_);
return v___x_891_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__356(void){
_start:
{
lean_object* v___x_892_; lean_object* v___x_893_; lean_object* v___x_894_; 
v___x_892_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__355, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__355_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__355);
v___x_893_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__353, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__353_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__353);
v___x_894_ = l_Rat_div(v___x_893_, v___x_892_);
return v___x_894_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__357(void){
_start:
{
lean_object* v___x_895_; lean_object* v___x_896_; 
v___x_895_ = lean_cstr_to_nat("370357000000000");
v___x_896_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_895_);
return v___x_896_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__358(void){
_start:
{
lean_object* v___x_897_; lean_object* v___x_898_; lean_object* v___x_899_; 
v___x_897_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__357, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__357_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__357);
v___x_898_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__356, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__356_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__356);
v___x_899_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_899_, 0, v___x_898_);
lean_ctor_set(v___x_899_, 1, v___x_897_);
return v___x_899_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__359(void){
_start:
{
lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; 
v___x_900_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__358, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__358_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__358);
v___x_901_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__352, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__352_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__352);
v___x_902_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__342));
v___x_903_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_903_, 0, v___x_902_);
lean_ctor_set(v___x_903_, 1, v___x_901_);
lean_ctor_set(v___x_903_, 2, v___x_900_);
return v___x_903_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__361(void){
_start:
{
lean_object* v___x_905_; lean_object* v___x_906_; lean_object* v___x_907_; 
v___x_905_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__139));
v___x_906_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__340, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__340_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__340);
v___x_907_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_907_, 0, v___x_906_);
lean_ctor_set(v___x_907_, 1, v___x_905_);
return v___x_907_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__362(void){
_start:
{
lean_object* v___x_908_; lean_object* v___x_909_; lean_object* v___x_910_; lean_object* v___x_911_; 
v___x_908_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__113);
v___x_909_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__361, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__361_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__361);
v___x_910_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__360));
v___x_911_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_911_, 0, v___x_910_);
lean_ctor_set(v___x_911_, 1, v___x_909_);
lean_ctor_set(v___x_911_, 2, v___x_908_);
return v___x_911_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__364(void){
_start:
{
lean_object* v___x_913_; lean_object* v___x_914_; lean_object* v___x_915_; 
v___x_913_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112);
v___x_914_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__42);
v___x_915_ = l_Rat_div(v___x_914_, v___x_913_);
return v___x_915_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__365(void){
_start:
{
lean_object* v___x_916_; lean_object* v___x_917_; 
v___x_916_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__364, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__364_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__364);
v___x_917_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_917_, 0, v___x_916_);
return v___x_917_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__366(void){
_start:
{
lean_object* v___x_918_; lean_object* v___x_919_; lean_object* v___x_920_; 
v___x_918_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__320, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__320_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__320);
v___x_919_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__365, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__365_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__365);
v___x_920_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_920_, 0, v___x_919_);
lean_ctor_set(v___x_920_, 1, v___x_918_);
return v___x_920_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__367(void){
_start:
{
lean_object* v___x_921_; lean_object* v___x_922_; lean_object* v___x_923_; 
v___x_921_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176);
v___x_922_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__366, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__366_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__366);
v___x_923_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_923_, 0, v___x_922_);
lean_ctor_set(v___x_923_, 1, v___x_921_);
return v___x_923_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__368(void){
_start:
{
lean_object* v___x_924_; lean_object* v___x_925_; lean_object* v___x_926_; 
v___x_924_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181);
v___x_925_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__367, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__367_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__367);
v___x_926_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_926_, 0, v___x_925_);
lean_ctor_set(v___x_926_, 1, v___x_924_);
return v___x_926_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__369(void){
_start:
{
lean_object* v___x_927_; lean_object* v___x_928_; lean_object* v___x_929_; 
v___x_927_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__184));
v___x_928_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__368, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__368_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__368);
v___x_929_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_929_, 0, v___x_928_);
lean_ctor_set(v___x_929_, 1, v___x_927_);
return v___x_929_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__370(void){
_start:
{
lean_object* v___x_930_; lean_object* v___x_931_; lean_object* v___x_932_; 
v___x_930_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__190));
v___x_931_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__369, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__369_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__369);
v___x_932_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_932_, 0, v___x_931_);
lean_ctor_set(v___x_932_, 1, v___x_930_);
return v___x_932_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__371(void){
_start:
{
lean_object* v___x_933_; lean_object* v___x_934_; lean_object* v___x_935_; 
v___x_933_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__344));
v___x_934_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__370, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__370_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__370);
v___x_935_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_935_, 0, v___x_934_);
lean_ctor_set(v___x_935_, 1, v___x_933_);
return v___x_935_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__373(void){
_start:
{
lean_object* v___x_938_; lean_object* v___x_939_; lean_object* v___x_940_; 
v___x_938_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__372));
v___x_939_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__371, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__371_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__371);
v___x_940_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_940_, 0, v___x_939_);
lean_ctor_set(v___x_940_, 1, v___x_938_);
return v___x_940_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__374(void){
_start:
{
lean_object* v___x_941_; lean_object* v___x_942_; lean_object* v___x_943_; 
v___x_941_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__326));
v___x_942_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__373, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__373_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__373);
v___x_943_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_943_, 0, v___x_942_);
lean_ctor_set(v___x_943_, 1, v___x_941_);
return v___x_943_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__377(void){
_start:
{
lean_object* v___x_950_; lean_object* v___x_951_; lean_object* v___x_952_; 
v___x_950_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__376));
v___x_951_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__374, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__374_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__374);
v___x_952_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_952_, 0, v___x_951_);
lean_ctor_set(v___x_952_, 1, v___x_950_);
return v___x_952_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__378(void){
_start:
{
lean_object* v___x_953_; lean_object* v___x_954_; lean_object* v___x_955_; 
v___x_953_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200));
v___x_954_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__377, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__377_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__377);
v___x_955_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_955_, 0, v___x_954_);
lean_ctor_set(v___x_955_, 1, v___x_953_);
return v___x_955_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__379(void){
_start:
{
lean_object* v___x_956_; lean_object* v___x_957_; 
v___x_956_ = lean_unsigned_to_nat(118303u);
v___x_957_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_956_);
return v___x_957_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__380(void){
_start:
{
lean_object* v___x_958_; 
v___x_958_ = lean_cstr_to_nat("10000000000000000000000000000");
return v___x_958_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__381(void){
_start:
{
lean_object* v___x_959_; lean_object* v___x_960_; 
v___x_959_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__380, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__380_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__380);
v___x_960_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_959_);
return v___x_960_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__382(void){
_start:
{
lean_object* v___x_961_; lean_object* v___x_962_; lean_object* v___x_963_; 
v___x_961_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__381, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__381_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__381);
v___x_962_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__379, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__379_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__379);
v___x_963_ = l_Rat_div(v___x_962_, v___x_961_);
return v___x_963_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__383(void){
_start:
{
lean_object* v___x_964_; lean_object* v___x_965_; lean_object* v___x_966_; 
v___x_964_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__357, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__357_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__357);
v___x_965_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__382, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__382_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__382);
v___x_966_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_966_, 0, v___x_965_);
lean_ctor_set(v___x_966_, 1, v___x_964_);
return v___x_966_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__384(void){
_start:
{
lean_object* v___x_967_; lean_object* v___x_968_; lean_object* v___x_969_; lean_object* v___x_970_; 
v___x_967_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__383, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__383_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__383);
v___x_968_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__378, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__378_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__378);
v___x_969_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__363));
v___x_970_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_970_, 0, v___x_969_);
lean_ctor_set(v___x_970_, 1, v___x_968_);
lean_ctor_set(v___x_970_, 2, v___x_967_);
return v___x_970_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__386(void){
_start:
{
lean_object* v___x_972_; lean_object* v___x_973_; lean_object* v___x_974_; 
v___x_972_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96);
v___x_973_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__319, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__319_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__319);
v___x_974_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_974_, 0, v___x_973_);
lean_ctor_set(v___x_974_, 1, v___x_972_);
return v___x_974_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__387(void){
_start:
{
lean_object* v___x_975_; lean_object* v___x_976_; lean_object* v___x_977_; 
v___x_975_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__133));
v___x_976_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__386, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__386_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__386);
v___x_977_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_977_, 0, v___x_976_);
lean_ctor_set(v___x_977_, 1, v___x_975_);
return v___x_977_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__388(void){
_start:
{
lean_object* v___x_978_; lean_object* v___x_979_; lean_object* v___x_980_; 
v___x_978_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__136));
v___x_979_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__387, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__387_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__387);
v___x_980_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_980_, 0, v___x_979_);
lean_ctor_set(v___x_980_, 1, v___x_978_);
return v___x_980_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__389(void){
_start:
{
lean_object* v___x_981_; lean_object* v___x_982_; lean_object* v___x_983_; 
v___x_981_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__139));
v___x_982_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__388, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__388_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__388);
v___x_983_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_983_, 0, v___x_982_);
lean_ctor_set(v___x_983_, 1, v___x_981_);
return v___x_983_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__390(void){
_start:
{
lean_object* v___x_984_; lean_object* v___x_985_; 
v___x_984_ = lean_unsigned_to_nat(12207u);
v___x_985_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_984_);
return v___x_985_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__391(void){
_start:
{
lean_object* v___x_986_; lean_object* v___x_987_; 
v___x_986_ = lean_unsigned_to_nat(3125000u);
v___x_987_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_986_);
return v___x_987_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__392(void){
_start:
{
lean_object* v___x_988_; lean_object* v___x_989_; lean_object* v___x_990_; 
v___x_988_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__391, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__391_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__391);
v___x_989_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__390, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__390_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__390);
v___x_990_ = l_Rat_div(v___x_989_, v___x_988_);
return v___x_990_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__393(void){
_start:
{
lean_object* v___x_991_; lean_object* v___x_992_; lean_object* v___x_993_; 
v___x_991_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__112);
v___x_992_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__392, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__392_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__392);
v___x_993_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_993_, 0, v___x_992_);
lean_ctor_set(v___x_993_, 1, v___x_991_);
return v___x_993_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__394(void){
_start:
{
lean_object* v___x_994_; lean_object* v___x_995_; lean_object* v___x_996_; lean_object* v___x_997_; 
v___x_994_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__393, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__393_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__393);
v___x_995_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__389, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__389_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__389);
v___x_996_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__385));
v___x_997_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_997_, 0, v___x_996_);
lean_ctor_set(v___x_997_, 1, v___x_995_);
lean_ctor_set(v___x_997_, 2, v___x_994_);
return v___x_997_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__396(void){
_start:
{
lean_object* v___x_999_; lean_object* v___x_1000_; lean_object* v___x_1001_; 
v___x_999_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__181);
v___x_1000_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__176);
v___x_1001_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1001_, 0, v___x_1000_);
lean_ctor_set(v___x_1001_, 1, v___x_999_);
return v___x_1001_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__397(void){
_start:
{
lean_object* v___x_1002_; lean_object* v___x_1003_; lean_object* v___x_1004_; 
v___x_1002_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__184));
v___x_1003_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__396, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__396_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__396);
v___x_1004_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1004_, 0, v___x_1003_);
lean_ctor_set(v___x_1004_, 1, v___x_1002_);
return v___x_1004_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__398(void){
_start:
{
lean_object* v___x_1005_; lean_object* v___x_1006_; lean_object* v___x_1007_; 
v___x_1005_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__326));
v___x_1006_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__397, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__397_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__397);
v___x_1007_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1007_, 0, v___x_1006_);
lean_ctor_set(v___x_1007_, 1, v___x_1005_);
return v___x_1007_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__399(void){
_start:
{
lean_object* v___x_1008_; lean_object* v___x_1009_; lean_object* v___x_1010_; 
v___x_1008_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__200));
v___x_1009_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__398, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__398_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__398);
v___x_1010_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1010_, 0, v___x_1009_);
lean_ctor_set(v___x_1010_, 1, v___x_1008_);
return v___x_1010_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__400(void){
_start:
{
lean_object* v___x_1011_; lean_object* v___x_1012_; 
v___x_1011_ = lean_unsigned_to_nat(95367u);
v___x_1012_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1011_);
return v___x_1012_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__401(void){
_start:
{
lean_object* v___x_1013_; lean_object* v___x_1014_; 
v___x_1013_ = lean_cstr_to_nat("5000000000000000000");
v___x_1014_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1013_);
return v___x_1014_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__402(void){
_start:
{
lean_object* v___x_1015_; lean_object* v___x_1016_; lean_object* v___x_1017_; 
v___x_1015_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__401, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__401_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__401);
v___x_1016_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__400, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__400_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__400);
v___x_1017_ = l_Rat_div(v___x_1016_, v___x_1015_);
return v___x_1017_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__403(void){
_start:
{
lean_object* v___x_1018_; lean_object* v___x_1019_; 
v___x_1018_ = lean_unsigned_to_nat(199997u);
v___x_1019_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1018_);
return v___x_1019_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__404(void){
_start:
{
lean_object* v___x_1020_; lean_object* v___x_1021_; 
v___x_1020_ = lean_unsigned_to_nat(500u);
v___x_1021_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1020_);
return v___x_1021_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__405(void){
_start:
{
lean_object* v___x_1022_; lean_object* v___x_1023_; lean_object* v___x_1024_; 
v___x_1022_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__404, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__404_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__404);
v___x_1023_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__403, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__403_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__403);
v___x_1024_ = l_Rat_div(v___x_1023_, v___x_1022_);
return v___x_1024_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__406(void){
_start:
{
lean_object* v___x_1025_; lean_object* v___x_1026_; lean_object* v___x_1027_; 
v___x_1025_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__405, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__405_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__405);
v___x_1026_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__402, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__402_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__402);
v___x_1027_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1027_, 0, v___x_1026_);
lean_ctor_set(v___x_1027_, 1, v___x_1025_);
return v___x_1027_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__407(void){
_start:
{
lean_object* v___x_1028_; lean_object* v___x_1029_; lean_object* v___x_1030_; lean_object* v___x_1031_; 
v___x_1028_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__406, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__406_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__406);
v___x_1029_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__399, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__399_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__399);
v___x_1030_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__395));
v___x_1031_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1031_, 0, v___x_1030_);
lean_ctor_set(v___x_1031_, 1, v___x_1029_);
lean_ctor_set(v___x_1031_, 2, v___x_1028_);
return v___x_1031_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__409(void){
_start:
{
lean_object* v___x_1033_; lean_object* v___x_1034_; lean_object* v___x_1035_; 
v___x_1033_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__190));
v___x_1034_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__96);
v___x_1035_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1035_, 0, v___x_1034_);
lean_ctor_set(v___x_1035_, 1, v___x_1033_);
return v___x_1035_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__410(void){
_start:
{
lean_object* v___x_1036_; lean_object* v___x_1037_; lean_object* v___x_1038_; lean_object* v___x_1039_; 
v___x_1036_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__103);
v___x_1037_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__409, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__409_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__409);
v___x_1038_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__408));
v___x_1039_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1039_, 0, v___x_1038_);
lean_ctor_set(v___x_1039_, 1, v___x_1037_);
lean_ctor_set(v___x_1039_, 2, v___x_1036_);
return v___x_1039_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__412(void){
_start:
{
lean_object* v___x_1041_; lean_object* v___x_1042_; lean_object* v___x_1043_; 
v___x_1041_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__179));
v___x_1042_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__396, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__396_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__396);
v___x_1043_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1043_, 0, v___x_1042_);
lean_ctor_set(v___x_1043_, 1, v___x_1041_);
return v___x_1043_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__413(void){
_start:
{
lean_object* v___x_1044_; lean_object* v___x_1045_; lean_object* v___x_1046_; 
v___x_1044_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__184));
v___x_1045_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__412, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__412_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__412);
v___x_1046_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1046_, 0, v___x_1045_);
lean_ctor_set(v___x_1046_, 1, v___x_1044_);
return v___x_1046_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__416(void){
_start:
{
lean_object* v___x_1053_; lean_object* v___x_1054_; lean_object* v___x_1055_; 
v___x_1053_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__415));
v___x_1054_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__413, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__413_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__413);
v___x_1055_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1055_, 0, v___x_1054_);
lean_ctor_set(v___x_1055_, 1, v___x_1053_);
return v___x_1055_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__417(void){
_start:
{
lean_object* v___x_1056_; lean_object* v___x_1057_; lean_object* v___x_1058_; 
v___x_1056_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__349));
v___x_1057_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__416, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__416_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__416);
v___x_1058_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1058_, 0, v___x_1057_);
lean_ctor_set(v___x_1058_, 1, v___x_1056_);
return v___x_1058_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__418(void){
_start:
{
lean_object* v___x_1059_; lean_object* v___x_1060_; 
v___x_1059_ = lean_unsigned_to_nat(476837u);
v___x_1060_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1059_);
return v___x_1060_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__419(void){
_start:
{
lean_object* v___x_1061_; 
v___x_1061_ = lean_cstr_to_nat("100000000000000000000");
return v___x_1061_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__420(void){
_start:
{
lean_object* v___x_1062_; lean_object* v___x_1063_; 
v___x_1062_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__419, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__419_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__419);
v___x_1063_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1062_);
return v___x_1063_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__421(void){
_start:
{
lean_object* v___x_1064_; lean_object* v___x_1065_; lean_object* v___x_1066_; 
v___x_1064_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__420, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__420_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__420);
v___x_1065_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__418, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__418_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__418);
v___x_1066_ = l_Rat_div(v___x_1065_, v___x_1064_);
return v___x_1066_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__422(void){
_start:
{
lean_object* v___x_1067_; lean_object* v___x_1068_; 
v___x_1067_ = lean_cstr_to_nat("3435930000000");
v___x_1068_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1067_);
return v___x_1068_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__423(void){
_start:
{
lean_object* v___x_1069_; lean_object* v___x_1070_; lean_object* v___x_1071_; 
v___x_1069_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__422, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__422_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__422);
v___x_1070_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__421, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__421_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__421);
v___x_1071_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1071_, 0, v___x_1070_);
lean_ctor_set(v___x_1071_, 1, v___x_1069_);
return v___x_1071_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__424(void){
_start:
{
lean_object* v___x_1072_; lean_object* v___x_1073_; lean_object* v___x_1074_; lean_object* v___x_1075_; 
v___x_1072_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__423, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__423_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__423);
v___x_1073_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__417, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__417_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__417);
v___x_1074_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__411));
v___x_1075_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1075_, 0, v___x_1074_);
lean_ctor_set(v___x_1075_, 1, v___x_1073_);
lean_ctor_set(v___x_1075_, 2, v___x_1072_);
return v___x_1075_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__428(void){
_start:
{
lean_object* v___x_1083_; lean_object* v___x_1084_; lean_object* v___x_1085_; 
v___x_1083_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__427));
v___x_1084_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__413, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__413_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__413);
v___x_1085_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1085_, 0, v___x_1084_);
lean_ctor_set(v___x_1085_, 1, v___x_1083_);
return v___x_1085_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__429(void){
_start:
{
lean_object* v___x_1086_; lean_object* v___x_1087_; 
v___x_1086_ = lean_unsigned_to_nat(250u);
v___x_1087_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1086_);
return v___x_1087_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__430(void){
_start:
{
lean_object* v___x_1088_; lean_object* v___x_1089_; lean_object* v___x_1090_; 
v___x_1088_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__429, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__429_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__429);
v___x_1089_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__403, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__403_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__403);
v___x_1090_ = l_Rat_div(v___x_1089_, v___x_1088_);
return v___x_1090_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__431(void){
_start:
{
lean_object* v___x_1091_; lean_object* v___x_1092_; lean_object* v___x_1093_; 
v___x_1091_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__430, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__430_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__430);
v___x_1092_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__421, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__421_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__421);
v___x_1093_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1093_, 0, v___x_1092_);
lean_ctor_set(v___x_1093_, 1, v___x_1091_);
return v___x_1093_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__432(void){
_start:
{
lean_object* v___x_1094_; lean_object* v___x_1095_; lean_object* v___x_1096_; lean_object* v___x_1097_; 
v___x_1094_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__431, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__431_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__431);
v___x_1095_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__428, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__428_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__428);
v___x_1096_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__425));
v___x_1097_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1097_, 0, v___x_1096_);
lean_ctor_set(v___x_1097_, 1, v___x_1095_);
lean_ctor_set(v___x_1097_, 2, v___x_1094_);
return v___x_1097_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__434(void){
_start:
{
lean_object* v___x_1099_; lean_object* v___x_1100_; 
v___x_1099_ = lean_unsigned_to_nat(81u);
v___x_1100_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1099_);
return v___x_1100_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__435(void){
_start:
{
lean_object* v___x_1101_; lean_object* v___x_1102_; 
v___x_1101_ = lean_unsigned_to_nat(100u);
v___x_1102_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1101_);
return v___x_1102_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__436(void){
_start:
{
lean_object* v___x_1103_; lean_object* v___x_1104_; lean_object* v___x_1105_; 
v___x_1103_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__435, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__435_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__435);
v___x_1104_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__434, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__434_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__434);
v___x_1105_ = l_Rat_div(v___x_1104_, v___x_1103_);
return v___x_1105_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__437(void){
_start:
{
lean_object* v___x_1106_; lean_object* v___x_1107_; 
v___x_1106_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__436, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__436_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__436);
v___x_1107_ = lean_alloc_ctor(0, 1, 0);
lean_ctor_set(v___x_1107_, 0, v___x_1106_);
return v___x_1107_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__438(void){
_start:
{
lean_object* v___x_1108_; lean_object* v___x_1109_; lean_object* v___x_1110_; 
v___x_1108_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__287, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__287_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__287);
v___x_1109_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__437, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__437_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__437);
v___x_1110_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1110_, 0, v___x_1109_);
lean_ctor_set(v___x_1110_, 1, v___x_1108_);
return v___x_1110_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__439(void){
_start:
{
lean_object* v___x_1111_; lean_object* v___x_1112_; lean_object* v___x_1113_; 
v___x_1111_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__272, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__272_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__272);
v___x_1112_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__438, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__438_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__438);
v___x_1113_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1113_, 0, v___x_1112_);
lean_ctor_set(v___x_1113_, 1, v___x_1111_);
return v___x_1113_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__440(void){
_start:
{
lean_object* v___x_1114_; lean_object* v___x_1115_; lean_object* v___x_1116_; 
v___x_1114_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__290));
v___x_1115_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__439, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__439_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__439);
v___x_1116_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1116_, 0, v___x_1115_);
lean_ctor_set(v___x_1116_, 1, v___x_1114_);
return v___x_1116_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__441(void){
_start:
{
lean_object* v___x_1117_; lean_object* v___x_1118_; lean_object* v___x_1119_; 
v___x_1117_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__275));
v___x_1118_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__440, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__440_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__440);
v___x_1119_ = lean_alloc_ctor(3, 2, 0);
lean_ctor_set(v___x_1119_, 0, v___x_1118_);
lean_ctor_set(v___x_1119_, 1, v___x_1117_);
return v___x_1119_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__442(void){
_start:
{
lean_object* v___x_1120_; lean_object* v___x_1121_; 
v___x_1120_ = lean_unsigned_to_nat(503771u);
v___x_1121_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1120_);
return v___x_1121_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__443(void){
_start:
{
lean_object* v___x_1122_; lean_object* v___x_1123_; lean_object* v___x_1124_; 
v___x_1122_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__110, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__110_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__110);
v___x_1123_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__442, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__442_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__442);
v___x_1124_ = l_Rat_div(v___x_1123_, v___x_1122_);
return v___x_1124_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__444(void){
_start:
{
lean_object* v___x_1125_; lean_object* v___x_1126_; 
v___x_1125_ = lean_unsigned_to_nat(324u);
v___x_1126_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1125_);
return v___x_1126_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__445(void){
_start:
{
lean_object* v___x_1127_; lean_object* v___x_1128_; 
v___x_1127_ = lean_unsigned_to_nat(25u);
v___x_1128_ = lp_mathlib_Nat_cast___at___00Mathlib_Meta_NormNum_evalNNRealRPow_spec__0(v___x_1127_);
return v___x_1128_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__446(void){
_start:
{
lean_object* v___x_1129_; lean_object* v___x_1130_; lean_object* v___x_1131_; 
v___x_1129_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__445, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__445_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__445);
v___x_1130_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__444, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__444_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__444);
v___x_1131_ = l_Rat_div(v___x_1130_, v___x_1129_);
return v___x_1131_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__447(void){
_start:
{
lean_object* v___x_1132_; lean_object* v___x_1133_; lean_object* v___x_1134_; 
v___x_1132_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__446, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__446_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__446);
v___x_1133_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__443, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__443_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__443);
v___x_1134_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1134_, 0, v___x_1133_);
lean_ctor_set(v___x_1134_, 1, v___x_1132_);
return v___x_1134_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__448(void){
_start:
{
lean_object* v___x_1135_; lean_object* v___x_1136_; lean_object* v___x_1137_; lean_object* v___x_1138_; 
v___x_1135_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__447, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__447_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__447);
v___x_1136_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__441, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__441_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__441);
v___x_1137_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__433));
v___x_1138_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1138_, 0, v___x_1137_);
lean_ctor_set(v___x_1138_, 1, v___x_1136_);
lean_ctor_set(v___x_1138_, 2, v___x_1135_);
return v___x_1138_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__449(void){
_start:
{
lean_object* v___x_1139_; lean_object* v___x_1140_; lean_object* v___x_1141_; 
v___x_1139_ = lean_box(0);
v___x_1140_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__448, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__448_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__448);
v___x_1141_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1141_, 0, v___x_1140_);
lean_ctor_set(v___x_1141_, 1, v___x_1139_);
return v___x_1141_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__450(void){
_start:
{
lean_object* v___x_1142_; lean_object* v___x_1143_; lean_object* v___x_1144_; 
v___x_1142_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__449, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__449_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__449);
v___x_1143_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__432, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__432_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__432);
v___x_1144_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1144_, 0, v___x_1143_);
lean_ctor_set(v___x_1144_, 1, v___x_1142_);
return v___x_1144_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__451(void){
_start:
{
lean_object* v___x_1145_; lean_object* v___x_1146_; lean_object* v___x_1147_; 
v___x_1145_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__450, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__450_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__450);
v___x_1146_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__424, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__424_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__424);
v___x_1147_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1147_, 0, v___x_1146_);
lean_ctor_set(v___x_1147_, 1, v___x_1145_);
return v___x_1147_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__452(void){
_start:
{
lean_object* v___x_1148_; lean_object* v___x_1149_; lean_object* v___x_1150_; 
v___x_1148_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__451, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__451_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__451);
v___x_1149_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__410, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__410_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__410);
v___x_1150_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1150_, 0, v___x_1149_);
lean_ctor_set(v___x_1150_, 1, v___x_1148_);
return v___x_1150_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__453(void){
_start:
{
lean_object* v___x_1151_; lean_object* v___x_1152_; lean_object* v___x_1153_; 
v___x_1151_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__452, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__452_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__452);
v___x_1152_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__407, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__407_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__407);
v___x_1153_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1153_, 0, v___x_1152_);
lean_ctor_set(v___x_1153_, 1, v___x_1151_);
return v___x_1153_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__454(void){
_start:
{
lean_object* v___x_1154_; lean_object* v___x_1155_; lean_object* v___x_1156_; 
v___x_1154_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__453, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__453_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__453);
v___x_1155_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__394, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__394_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__394);
v___x_1156_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1156_, 0, v___x_1155_);
lean_ctor_set(v___x_1156_, 1, v___x_1154_);
return v___x_1156_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__455(void){
_start:
{
lean_object* v___x_1157_; lean_object* v___x_1158_; lean_object* v___x_1159_; 
v___x_1157_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__454, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__454_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__454);
v___x_1158_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__384, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__384_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__384);
v___x_1159_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1159_, 0, v___x_1158_);
lean_ctor_set(v___x_1159_, 1, v___x_1157_);
return v___x_1159_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__456(void){
_start:
{
lean_object* v___x_1160_; lean_object* v___x_1161_; lean_object* v___x_1162_; 
v___x_1160_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__455, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__455_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__455);
v___x_1161_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__362, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__362_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__362);
v___x_1162_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1162_, 0, v___x_1161_);
lean_ctor_set(v___x_1162_, 1, v___x_1160_);
return v___x_1162_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__457(void){
_start:
{
lean_object* v___x_1163_; lean_object* v___x_1164_; lean_object* v___x_1165_; 
v___x_1163_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__456, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__456_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__456);
v___x_1164_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__359, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__359_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__359);
v___x_1165_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1165_, 0, v___x_1164_);
lean_ctor_set(v___x_1165_, 1, v___x_1163_);
return v___x_1165_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__458(void){
_start:
{
lean_object* v___x_1166_; lean_object* v___x_1167_; lean_object* v___x_1168_; 
v___x_1166_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__457, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__457_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__457);
v___x_1167_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__341, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__341_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__341);
v___x_1168_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1168_, 0, v___x_1167_);
lean_ctor_set(v___x_1168_, 1, v___x_1166_);
return v___x_1168_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__459(void){
_start:
{
lean_object* v___x_1169_; lean_object* v___x_1170_; lean_object* v___x_1171_; 
v___x_1169_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__458, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__458_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__458);
v___x_1170_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__338, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__338_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__338);
v___x_1171_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1171_, 0, v___x_1170_);
lean_ctor_set(v___x_1171_, 1, v___x_1169_);
return v___x_1171_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__460(void){
_start:
{
lean_object* v___x_1172_; lean_object* v___x_1173_; lean_object* v___x_1174_; 
v___x_1172_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__459, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__459_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__459);
v___x_1173_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__317, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__317_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__317);
v___x_1174_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1174_, 0, v___x_1173_);
lean_ctor_set(v___x_1174_, 1, v___x_1172_);
return v___x_1174_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__461(void){
_start:
{
lean_object* v___x_1175_; lean_object* v___x_1176_; lean_object* v___x_1177_; 
v___x_1175_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__460, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__460_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__460);
v___x_1176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__306, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__306_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__306);
v___x_1177_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1177_, 0, v___x_1176_);
lean_ctor_set(v___x_1177_, 1, v___x_1175_);
return v___x_1177_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__462(void){
_start:
{
lean_object* v___x_1178_; lean_object* v___x_1179_; lean_object* v___x_1180_; 
v___x_1178_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__461, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__461_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__461);
v___x_1179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__304, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__304_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__304);
v___x_1180_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1180_, 0, v___x_1179_);
lean_ctor_set(v___x_1180_, 1, v___x_1178_);
return v___x_1180_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__463(void){
_start:
{
lean_object* v___x_1181_; lean_object* v___x_1182_; lean_object* v___x_1183_; 
v___x_1181_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__462, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__462_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__462);
v___x_1182_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__292, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__292_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__292);
v___x_1183_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1183_, 0, v___x_1182_);
lean_ctor_set(v___x_1183_, 1, v___x_1181_);
return v___x_1183_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__464(void){
_start:
{
lean_object* v___x_1184_; lean_object* v___x_1185_; lean_object* v___x_1186_; 
v___x_1184_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__463, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__463_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__463);
v___x_1185_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__283, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__283_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__283);
v___x_1186_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1186_, 0, v___x_1185_);
lean_ctor_set(v___x_1186_, 1, v___x_1184_);
return v___x_1186_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__465(void){
_start:
{
lean_object* v___x_1187_; lean_object* v___x_1188_; lean_object* v___x_1189_; 
v___x_1187_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__464, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__464_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__464);
v___x_1188_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__234, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__234_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__234);
v___x_1189_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1189_, 0, v___x_1188_);
lean_ctor_set(v___x_1189_, 1, v___x_1187_);
return v___x_1189_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__466(void){
_start:
{
lean_object* v___x_1190_; lean_object* v___x_1191_; lean_object* v___x_1192_; 
v___x_1190_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__465, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__465_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__465);
v___x_1191_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__231, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__231_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__231);
v___x_1192_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1192_, 0, v___x_1191_);
lean_ctor_set(v___x_1192_, 1, v___x_1190_);
return v___x_1192_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__467(void){
_start:
{
lean_object* v___x_1193_; lean_object* v___x_1194_; lean_object* v___x_1195_; 
v___x_1193_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__466, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__466_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__466);
v___x_1194_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__208, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__208_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__208);
v___x_1195_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1195_, 0, v___x_1194_);
lean_ctor_set(v___x_1195_, 1, v___x_1193_);
return v___x_1195_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__468(void){
_start:
{
lean_object* v___x_1196_; lean_object* v___x_1197_; lean_object* v___x_1198_; 
v___x_1196_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__467, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__467_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__467);
v___x_1197_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__119, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__119_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__119);
v___x_1198_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1198_, 0, v___x_1197_);
lean_ctor_set(v___x_1198_, 1, v___x_1196_);
return v___x_1198_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__469(void){
_start:
{
lean_object* v___x_1199_; lean_object* v___x_1200_; lean_object* v___x_1201_; 
v___x_1199_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__468, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__468_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__468);
v___x_1200_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__114, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__114_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__114);
v___x_1201_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1201_, 0, v___x_1200_);
lean_ctor_set(v___x_1201_, 1, v___x_1199_);
return v___x_1201_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__470(void){
_start:
{
lean_object* v___x_1202_; lean_object* v___x_1203_; lean_object* v___x_1204_; 
v___x_1202_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__469, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__469_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__469);
v___x_1203_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__104, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__104_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__104);
v___x_1204_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1204_, 0, v___x_1203_);
lean_ctor_set(v___x_1204_, 1, v___x_1202_);
return v___x_1204_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__471(void){
_start:
{
lean_object* v___x_1205_; lean_object* v___x_1206_; lean_object* v___x_1207_; 
v___x_1205_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__470, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__470_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__470);
v___x_1206_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__86, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__86_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__86);
v___x_1207_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1207_, 0, v___x_1206_);
lean_ctor_set(v___x_1207_, 1, v___x_1205_);
return v___x_1207_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__472(void){
_start:
{
lean_object* v___x_1208_; lean_object* v___x_1209_; lean_object* v___x_1210_; lean_object* v___x_1211_; 
v___x_1208_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__471, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__471_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__471);
v___x_1209_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__79, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__79_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__79);
v___x_1210_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__41));
v___x_1211_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_1211_, 0, v___x_1210_);
lean_ctor_set(v___x_1211_, 1, v___x_1209_);
lean_ctor_set(v___x_1211_, 2, v___x_1208_);
return v___x_1211_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate(void){
_start:
{
lean_object* v___x_1212_; 
v___x_1212_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__472, &lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__472_once, _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate___closed__472);
return v___x_1212_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_Check(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Coefficients_DeepTransformerSgd(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate = _init_lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Coefficients_DeepTransformerSgd_certificate);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
