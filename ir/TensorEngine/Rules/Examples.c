// Lean compiler output
// Module: TensorEngine.Rules.Examples
// Imports: public import Init public meta import Init public import TensorEngine.Rules.ExamplesBasic public import TensorEngine.Rules.Graph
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
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_width(lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_seq(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_width(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_depth(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_width(lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "sign"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "W_in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "b_in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "W_h1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "b_h1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__8_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "W_out"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__10_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "b_out"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__12_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__15_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__19_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__22_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*12 + 0, .m_other = 12, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__18_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__20_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__21_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__22_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__23_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__19_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__24_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "linear"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "-"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_linear(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "bias"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_bias(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "act"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "relu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*6 + 0, .m_other = 6, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__24_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_relu(lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__3;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "h0"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__12;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "h1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__14;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__15;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__24;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_ops;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "embed"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ln"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_q"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_k"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_v"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_o"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "ln_f"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "unembed"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__14_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__15_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__13_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__18_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__19_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__20_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__21_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__21_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__22_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*12 + 0, .m_other = 12, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__23_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__20_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__21_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__22_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__23_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__19_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__24_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__24_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_linear(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "rms"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__2_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*6 + 0, .m_other = 6, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__24_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__7_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__6;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "contract"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "scores"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__11_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__12;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(3) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*6 + 0, .m_other = 6, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__24_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__16;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "softmax"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "probs"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__18_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__19;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*6 + 0, .m_other = 6, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__24_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__21_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__22;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "attend"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "attn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__24_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__25;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(7) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__26_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__27_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__31;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "reshape"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__32_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "merge"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__33_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__34;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(8) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__35_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__36_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__36;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__37;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__38;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__39;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__40;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "add"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__41 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__41_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "res"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__42_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__43_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__43;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(10) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__44_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__44_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__45_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__46;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__47;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__48_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__48;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__52;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__53_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__53;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__54;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__55;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__56;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__57;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__58;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__59;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__60;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__61_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__61;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_ops;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "ln_attn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "q_norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "k_norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "ln_mlp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "W_up"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "W_down"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__12_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__15_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__18_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__19_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__20_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__21_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__21_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*12 + 0, .m_other = 12, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__22_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__20_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__21_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__22_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__23_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__19_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__23_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_assumptions = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__23_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_linear___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*6 + 0, .m_other = 6, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__23_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_linear___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_linear___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_linear(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*6 + 0, .m_other = 6, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__23_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_norm(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "residual"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__6;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__7_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__8_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Deep_plain_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_plain(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__1;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*6 + 0, .m_other = 6, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__23_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__12;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(7) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__35_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__14;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(9) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__16;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(10) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__20_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__17_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__18;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(11) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__19_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__21;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "res_attn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__22_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__25;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(16) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__26_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "gelu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__27_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__29;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "res_mlp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__30_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__35;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__36_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__36;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__37;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__38;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__39;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__40;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__41;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__42;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__43_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__43;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__44;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__45_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__45;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__46;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__47;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__48_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__48;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__52;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__53_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__53;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__54;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_ops;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_linear(lean_object* v_name_70_, lean_object* v_i_71_, lean_object* v_fi_72_, lean_object* v_fo_73_, lean_object* v_sigma_74_, lean_object* v_mu_75_, lean_object* v_exact_76_){
_start:
{
lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; uint8_t v___x_80_; lean_object* v___x_81_; lean_object* v___x_82_; lean_object* v___x_83_; lean_object* v___x_84_; lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___x_88_; lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; 
v___x_77_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__0));
v___x_78_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
lean_inc_ref(v_name_70_);
v___x_79_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_79_, 0, v_name_70_);
v___x_80_ = 0;
v___x_81_ = lean_box(0);
v___x_82_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2));
v___x_83_ = lean_box(0);
v___x_84_ = lean_unsigned_to_nat(0u);
lean_inc(v_fi_72_);
v___x_85_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_85_, 0, v_fi_72_);
lean_ctor_set(v___x_85_, 1, v___x_81_);
v___x_86_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_87_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
lean_inc(v_fo_73_);
v___x_88_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_88_, 0, v___x_77_);
lean_ctor_set(v___x_88_, 1, v___x_78_);
lean_ctor_set(v___x_88_, 2, v___x_79_);
lean_ctor_set(v___x_88_, 3, v_fi_72_);
lean_ctor_set(v___x_88_, 4, v_fo_73_);
lean_ctor_set(v___x_88_, 5, v___x_82_);
lean_ctor_set(v___x_88_, 6, v___x_83_);
lean_ctor_set(v___x_88_, 7, v___x_83_);
lean_ctor_set(v___x_88_, 8, v___x_83_);
lean_ctor_set(v___x_88_, 9, v___x_78_);
lean_ctor_set(v___x_88_, 10, v___x_83_);
lean_ctor_set(v___x_88_, 11, v___x_83_);
lean_ctor_set(v___x_88_, 12, v___x_83_);
lean_ctor_set(v___x_88_, 13, v___x_83_);
lean_ctor_set(v___x_88_, 14, v___x_83_);
lean_ctor_set(v___x_88_, 15, v___x_83_);
lean_ctor_set(v___x_88_, 16, v___x_83_);
lean_ctor_set(v___x_88_, 17, v___x_83_);
lean_ctor_set(v___x_88_, 18, v___x_83_);
lean_ctor_set(v___x_88_, 19, v___x_83_);
lean_ctor_set(v___x_88_, 20, v___x_83_);
lean_ctor_set(v___x_88_, 21, v___x_83_);
lean_ctor_set(v___x_88_, 22, v___x_83_);
lean_ctor_set(v___x_88_, 23, v___x_84_);
lean_ctor_set(v___x_88_, 24, v___x_83_);
lean_ctor_set(v___x_88_, 25, v___x_85_);
lean_ctor_set(v___x_88_, 26, v_fo_73_);
lean_ctor_set(v___x_88_, 27, v_name_70_);
lean_ctor_set(v___x_88_, 28, v___x_86_);
lean_ctor_set(v___x_88_, 29, v___x_81_);
lean_ctor_set(v___x_88_, 30, v___x_83_);
lean_ctor_set(v___x_88_, 31, v___x_83_);
lean_ctor_set(v___x_88_, 32, v___x_83_);
lean_ctor_set(v___x_88_, 33, v___x_83_);
lean_ctor_set(v___x_88_, 34, v___x_87_);
lean_ctor_set(v___x_88_, 35, v___x_83_);
lean_ctor_set(v___x_88_, 36, v___x_83_);
lean_ctor_set_uint8(v___x_88_, sizeof(void*)*37, v___x_80_);
lean_ctor_set_uint8(v___x_88_, sizeof(void*)*37 + 1, v___x_80_);
lean_ctor_set_uint8(v___x_88_, sizeof(void*)*37 + 2, v___x_80_);
lean_ctor_set_uint8(v___x_88_, sizeof(void*)*37 + 3, v___x_80_);
lean_ctor_set_uint8(v___x_88_, sizeof(void*)*37 + 4, v___x_80_);
lean_ctor_set_uint8(v___x_88_, sizeof(void*)*37 + 5, v___x_80_);
lean_ctor_set_uint8(v___x_88_, sizeof(void*)*37 + 6, v___x_80_);
lean_ctor_set_uint8(v___x_88_, sizeof(void*)*37 + 7, v___x_80_);
lean_ctor_set_uint8(v___x_88_, sizeof(void*)*37 + 8, v___x_80_);
v___x_89_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_89_, 0, v_i_71_);
lean_ctor_set(v___x_89_, 1, v___x_81_);
v___x_90_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_90_, 0, v_sigma_74_);
v___x_91_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_91_, 0, v_mu_75_);
lean_inc_ref(v___x_91_);
v___x_92_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_92_, 0, v___x_90_);
lean_ctor_set(v___x_92_, 1, v___x_91_);
lean_ctor_set(v___x_92_, 2, v___x_91_);
v___x_93_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_93_, 0, v___x_92_);
v___x_94_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions));
v___x_95_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5));
v___x_96_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_96_, 0, v_exact_76_);
v___x_97_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_97_, 0, v___x_94_);
lean_ctor_set(v___x_97_, 1, v___x_95_);
lean_ctor_set(v___x_97_, 2, v___x_82_);
lean_ctor_set(v___x_97_, 3, v___x_96_);
lean_ctor_set(v___x_97_, 4, v___x_87_);
lean_ctor_set(v___x_97_, 5, v___x_83_);
v___x_98_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_98_, 0, v___x_88_);
lean_ctor_set(v___x_98_, 1, v___x_89_);
lean_ctor_set(v___x_98_, 2, v___x_93_);
lean_ctor_set(v___x_98_, 3, v___x_97_);
lean_ctor_set(v___x_98_, 4, v___x_83_);
return v___x_98_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_bias(lean_object* v_name_105_, lean_object* v_i_106_, lean_object* v_n_107_, lean_object* v_exact_108_){
_start:
{
lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; uint8_t v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; 
v___x_109_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__0));
v___x_110_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
lean_inc_ref(v_name_105_);
v___x_111_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_111_, 0, v_name_105_);
v___x_112_ = lean_box(0);
v___x_113_ = 0;
v___x_114_ = lean_box(0);
v___x_115_ = lean_unsigned_to_nat(0u);
lean_inc_n(v_n_107_, 2);
v___x_116_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_116_, 0, v_n_107_);
lean_ctor_set(v___x_116_, 1, v___x_112_);
v___x_117_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_118_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_119_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_119_, 0, v___x_109_);
lean_ctor_set(v___x_119_, 1, v___x_110_);
lean_ctor_set(v___x_119_, 2, v___x_111_);
lean_ctor_set(v___x_119_, 3, v___x_112_);
lean_ctor_set(v___x_119_, 4, v_n_107_);
lean_ctor_set(v___x_119_, 5, v___x_114_);
lean_ctor_set(v___x_119_, 6, v___x_114_);
lean_ctor_set(v___x_119_, 7, v___x_114_);
lean_ctor_set(v___x_119_, 8, v___x_114_);
lean_ctor_set(v___x_119_, 9, v___x_110_);
lean_ctor_set(v___x_119_, 10, v___x_114_);
lean_ctor_set(v___x_119_, 11, v___x_114_);
lean_ctor_set(v___x_119_, 12, v___x_114_);
lean_ctor_set(v___x_119_, 13, v___x_114_);
lean_ctor_set(v___x_119_, 14, v___x_114_);
lean_ctor_set(v___x_119_, 15, v___x_114_);
lean_ctor_set(v___x_119_, 16, v___x_114_);
lean_ctor_set(v___x_119_, 17, v___x_114_);
lean_ctor_set(v___x_119_, 18, v___x_114_);
lean_ctor_set(v___x_119_, 19, v___x_114_);
lean_ctor_set(v___x_119_, 20, v___x_114_);
lean_ctor_set(v___x_119_, 21, v___x_114_);
lean_ctor_set(v___x_119_, 22, v___x_114_);
lean_ctor_set(v___x_119_, 23, v___x_115_);
lean_ctor_set(v___x_119_, 24, v___x_114_);
lean_ctor_set(v___x_119_, 25, v___x_116_);
lean_ctor_set(v___x_119_, 26, v_n_107_);
lean_ctor_set(v___x_119_, 27, v_name_105_);
lean_ctor_set(v___x_119_, 28, v___x_117_);
lean_ctor_set(v___x_119_, 29, v___x_112_);
lean_ctor_set(v___x_119_, 30, v___x_114_);
lean_ctor_set(v___x_119_, 31, v___x_114_);
lean_ctor_set(v___x_119_, 32, v___x_114_);
lean_ctor_set(v___x_119_, 33, v___x_114_);
lean_ctor_set(v___x_119_, 34, v___x_118_);
lean_ctor_set(v___x_119_, 35, v___x_114_);
lean_ctor_set(v___x_119_, 36, v___x_114_);
lean_ctor_set_uint8(v___x_119_, sizeof(void*)*37, v___x_113_);
lean_ctor_set_uint8(v___x_119_, sizeof(void*)*37 + 1, v___x_113_);
lean_ctor_set_uint8(v___x_119_, sizeof(void*)*37 + 2, v___x_113_);
lean_ctor_set_uint8(v___x_119_, sizeof(void*)*37 + 3, v___x_113_);
lean_ctor_set_uint8(v___x_119_, sizeof(void*)*37 + 4, v___x_113_);
lean_ctor_set_uint8(v___x_119_, sizeof(void*)*37 + 5, v___x_113_);
lean_ctor_set_uint8(v___x_119_, sizeof(void*)*37 + 6, v___x_113_);
lean_ctor_set_uint8(v___x_119_, sizeof(void*)*37 + 7, v___x_113_);
lean_ctor_set_uint8(v___x_119_, sizeof(void*)*37 + 8, v___x_113_);
v___x_120_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_120_, 0, v_i_106_);
lean_ctor_set(v___x_120_, 1, v___x_112_);
v___x_121_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_bias___closed__2));
v___x_122_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions));
v___x_123_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5));
v___x_124_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_124_, 0, v_exact_108_);
v___x_125_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_125_, 0, v___x_122_);
lean_ctor_set(v___x_125_, 1, v___x_123_);
lean_ctor_set(v___x_125_, 2, v___x_114_);
lean_ctor_set(v___x_125_, 3, v___x_124_);
lean_ctor_set(v___x_125_, 4, v___x_118_);
lean_ctor_set(v___x_125_, 5, v___x_114_);
v___x_126_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_126_, 0, v___x_119_);
lean_ctor_set(v___x_126_, 1, v___x_120_);
lean_ctor_set(v___x_126_, 2, v___x_121_);
lean_ctor_set(v___x_126_, 3, v___x_125_);
lean_ctor_set(v___x_126_, 4, v___x_114_);
return v___x_126_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Mlp2_relu(lean_object* v_name_135_, lean_object* v_i_136_, lean_object* v_n_137_){
_start:
{
lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; uint8_t v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_138_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__0));
v___x_139_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__1));
v___x_140_ = lean_box(0);
v___x_141_ = lean_box(0);
v___x_142_ = 0;
v___x_143_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_144_ = lean_unsigned_to_nat(0u);
lean_inc(v_n_137_);
v___x_145_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_145_, 0, v_n_137_);
lean_ctor_set(v___x_145_, 1, v___x_141_);
v___x_146_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_147_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_148_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_148_, 0, v___x_138_);
lean_ctor_set(v___x_148_, 1, v___x_139_);
lean_ctor_set(v___x_148_, 2, v___x_140_);
lean_ctor_set(v___x_148_, 3, v___x_141_);
lean_ctor_set(v___x_148_, 4, v___x_141_);
lean_ctor_set(v___x_148_, 5, v___x_140_);
lean_ctor_set(v___x_148_, 6, v___x_140_);
lean_ctor_set(v___x_148_, 7, v___x_140_);
lean_ctor_set(v___x_148_, 8, v___x_140_);
lean_ctor_set(v___x_148_, 9, v___x_143_);
lean_ctor_set(v___x_148_, 10, v___x_140_);
lean_ctor_set(v___x_148_, 11, v___x_140_);
lean_ctor_set(v___x_148_, 12, v___x_140_);
lean_ctor_set(v___x_148_, 13, v___x_140_);
lean_ctor_set(v___x_148_, 14, v___x_140_);
lean_ctor_set(v___x_148_, 15, v___x_140_);
lean_ctor_set(v___x_148_, 16, v___x_140_);
lean_ctor_set(v___x_148_, 17, v___x_140_);
lean_ctor_set(v___x_148_, 18, v___x_140_);
lean_ctor_set(v___x_148_, 19, v___x_140_);
lean_ctor_set(v___x_148_, 20, v___x_140_);
lean_ctor_set(v___x_148_, 21, v___x_140_);
lean_ctor_set(v___x_148_, 22, v___x_140_);
lean_ctor_set(v___x_148_, 23, v___x_144_);
lean_ctor_set(v___x_148_, 24, v___x_140_);
lean_ctor_set(v___x_148_, 25, v___x_145_);
lean_ctor_set(v___x_148_, 26, v_n_137_);
lean_ctor_set(v___x_148_, 27, v_name_135_);
lean_ctor_set(v___x_148_, 28, v___x_146_);
lean_ctor_set(v___x_148_, 29, v___x_141_);
lean_ctor_set(v___x_148_, 30, v___x_140_);
lean_ctor_set(v___x_148_, 31, v___x_140_);
lean_ctor_set(v___x_148_, 32, v___x_140_);
lean_ctor_set(v___x_148_, 33, v___x_140_);
lean_ctor_set(v___x_148_, 34, v___x_147_);
lean_ctor_set(v___x_148_, 35, v___x_140_);
lean_ctor_set(v___x_148_, 36, v___x_140_);
lean_ctor_set_uint8(v___x_148_, sizeof(void*)*37, v___x_142_);
lean_ctor_set_uint8(v___x_148_, sizeof(void*)*37 + 1, v___x_142_);
lean_ctor_set_uint8(v___x_148_, sizeof(void*)*37 + 2, v___x_142_);
lean_ctor_set_uint8(v___x_148_, sizeof(void*)*37 + 3, v___x_142_);
lean_ctor_set_uint8(v___x_148_, sizeof(void*)*37 + 4, v___x_142_);
lean_ctor_set_uint8(v___x_148_, sizeof(void*)*37 + 5, v___x_142_);
lean_ctor_set_uint8(v___x_148_, sizeof(void*)*37 + 6, v___x_142_);
lean_ctor_set_uint8(v___x_148_, sizeof(void*)*37 + 7, v___x_142_);
lean_ctor_set_uint8(v___x_148_, sizeof(void*)*37 + 8, v___x_142_);
v___x_149_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_149_, 0, v_i_136_);
lean_ctor_set(v___x_149_, 1, v___x_141_);
v___x_150_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__2));
v___x_151_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_151_, 0, v___x_148_);
lean_ctor_set(v___x_151_, 1, v___x_149_);
lean_ctor_set(v___x_151_, 2, v___x_140_);
lean_ctor_set(v___x_151_, 3, v___x_150_);
lean_ctor_set(v___x_151_, 4, v___x_140_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; 
v___x_152_ = lean_unsigned_to_nat(1u);
v___x_153_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_152_);
return v___x_153_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1(void){
_start:
{
lean_object* v___x_154_; lean_object* v___x_155_; 
v___x_154_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0);
v___x_155_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_width(v___x_154_);
return v___x_155_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__2(void){
_start:
{
lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; 
v___x_156_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1);
v___x_157_ = lean_box(0);
v___x_158_ = lean_unsigned_to_nat(0u);
v___x_159_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__1));
v___x_160_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_linear(v___x_159_, v___x_158_, v___x_157_, v___x_156_, v___x_157_, v___x_157_, v___x_157_);
return v___x_160_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__3(void){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; 
v___x_161_ = lean_box(0);
v___x_162_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1);
v___x_163_ = lean_unsigned_to_nat(1u);
v___x_164_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__3));
v___x_165_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_bias(v___x_164_, v___x_163_, v___x_162_, v___x_161_);
return v___x_165_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__5(void){
_start:
{
lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___x_169_; lean_object* v___x_170_; 
v___x_167_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1);
v___x_168_ = lean_unsigned_to_nat(2u);
v___x_169_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__4));
v___x_170_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_relu(v___x_169_, v___x_168_, v___x_167_);
return v___x_170_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6(void){
_start:
{
lean_object* v___x_171_; lean_object* v___x_172_; 
v___x_171_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0);
v___x_172_ = l_Rat_neg(v___x_171_);
return v___x_172_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__7(void){
_start:
{
lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_173_ = lean_unsigned_to_nat(2u);
v___x_174_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_173_);
return v___x_174_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8(void){
_start:
{
lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; 
v___x_175_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__7);
v___x_176_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6);
v___x_177_ = l_Rat_div(v___x_176_, v___x_175_);
return v___x_177_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__9(void){
_start:
{
lean_object* v___x_178_; lean_object* v___x_179_; 
v___x_178_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8);
v___x_179_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_width(v___x_178_);
return v___x_179_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__10(void){
_start:
{
lean_object* v___x_180_; lean_object* v___x_181_; 
v___x_180_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6);
v___x_181_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_width(v___x_180_);
return v___x_181_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__11(void){
_start:
{
lean_object* v___x_182_; lean_object* v___x_183_; lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; 
v___x_182_ = lean_box(0);
v___x_183_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__10);
v___x_184_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__9);
v___x_185_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1);
v___x_186_ = lean_unsigned_to_nat(3u);
v___x_187_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__5));
v___x_188_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_linear(v___x_187_, v___x_186_, v___x_185_, v___x_185_, v___x_184_, v___x_183_, v___x_182_);
return v___x_188_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__12(void){
_start:
{
lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; 
v___x_189_ = lean_box(0);
v___x_190_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1);
v___x_191_ = lean_unsigned_to_nat(4u);
v___x_192_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__7));
v___x_193_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_bias(v___x_192_, v___x_191_, v___x_190_, v___x_189_);
return v___x_193_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__14(void){
_start:
{
lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; 
v___x_195_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1);
v___x_196_ = lean_unsigned_to_nat(5u);
v___x_197_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__13));
v___x_198_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_relu(v___x_197_, v___x_196_, v___x_195_);
return v___x_198_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__15(void){
_start:
{
lean_object* v___x_199_; lean_object* v___x_200_; lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___x_203_; lean_object* v___x_204_; 
v___x_199_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__10);
v___x_200_ = lean_box(0);
v___x_201_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__1);
v___x_202_ = lean_unsigned_to_nat(6u);
v___x_203_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__9));
v___x_204_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_linear(v___x_203_, v___x_202_, v___x_201_, v___x_200_, v___x_199_, v___x_199_, v___x_200_);
return v___x_204_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__16(void){
_start:
{
lean_object* v___x_205_; lean_object* v___x_206_; lean_object* v___x_207_; lean_object* v___x_208_; lean_object* v___x_209_; 
v___x_205_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__9);
v___x_206_ = lean_box(0);
v___x_207_ = lean_unsigned_to_nat(7u);
v___x_208_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_assumptions___closed__11));
v___x_209_ = lp_TensorEngine_TensorEngine_Rules_Mlp2_bias(v___x_208_, v___x_207_, v___x_206_, v___x_205_);
return v___x_209_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__17(void){
_start:
{
lean_object* v___x_210_; lean_object* v___x_211_; lean_object* v___x_212_; 
v___x_210_ = lean_box(0);
v___x_211_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__16, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__16);
v___x_212_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_212_, 0, v___x_211_);
lean_ctor_set(v___x_212_, 1, v___x_210_);
return v___x_212_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__18(void){
_start:
{
lean_object* v___x_213_; lean_object* v___x_214_; lean_object* v___x_215_; 
v___x_213_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__17, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__17);
v___x_214_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__15, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__15);
v___x_215_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_215_, 0, v___x_214_);
lean_ctor_set(v___x_215_, 1, v___x_213_);
return v___x_215_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__19(void){
_start:
{
lean_object* v___x_216_; lean_object* v___x_217_; lean_object* v___x_218_; 
v___x_216_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__18, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__18);
v___x_217_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__14, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__14);
v___x_218_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_218_, 0, v___x_217_);
lean_ctor_set(v___x_218_, 1, v___x_216_);
return v___x_218_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__20(void){
_start:
{
lean_object* v___x_219_; lean_object* v___x_220_; lean_object* v___x_221_; 
v___x_219_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__19, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__19);
v___x_220_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__12, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__12);
v___x_221_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_221_, 0, v___x_220_);
lean_ctor_set(v___x_221_, 1, v___x_219_);
return v___x_221_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__21(void){
_start:
{
lean_object* v___x_222_; lean_object* v___x_223_; lean_object* v___x_224_; 
v___x_222_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__20, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__20);
v___x_223_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__11, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__11);
v___x_224_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_224_, 0, v___x_223_);
lean_ctor_set(v___x_224_, 1, v___x_222_);
return v___x_224_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__22(void){
_start:
{
lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_227_; 
v___x_225_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__21, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__21);
v___x_226_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__5, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__5);
v___x_227_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_227_, 0, v___x_226_);
lean_ctor_set(v___x_227_, 1, v___x_225_);
return v___x_227_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__23(void){
_start:
{
lean_object* v___x_228_; lean_object* v___x_229_; lean_object* v___x_230_; 
v___x_228_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__22, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__22);
v___x_229_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__3, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__3);
v___x_230_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_230_, 0, v___x_229_);
lean_ctor_set(v___x_230_, 1, v___x_228_);
return v___x_230_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__24(void){
_start:
{
lean_object* v___x_231_; lean_object* v___x_232_; lean_object* v___x_233_; 
v___x_231_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__23, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__23);
v___x_232_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__2);
v___x_233_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_233_, 0, v___x_232_);
lean_ctor_set(v___x_233_, 1, v___x_231_);
return v___x_233_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops(void){
_start:
{
lean_object* v___x_234_; 
v___x_234_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__24, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__24);
return v___x_234_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_linear(lean_object* v_name_302_, lean_object* v_i_303_, lean_object* v_fi_304_, lean_object* v_fo_305_, lean_object* v_sigma_306_, lean_object* v_mu_307_, lean_object* v_exact_308_){
_start:
{
lean_object* v___x_309_; lean_object* v___x_310_; lean_object* v___x_311_; uint8_t v___x_312_; lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; lean_object* v___x_317_; lean_object* v___x_318_; lean_object* v___x_319_; lean_object* v___x_320_; lean_object* v___x_321_; lean_object* v___x_322_; lean_object* v___x_323_; lean_object* v___x_324_; lean_object* v___x_325_; lean_object* v___x_326_; lean_object* v___x_327_; lean_object* v___x_328_; lean_object* v___x_329_; lean_object* v___x_330_; 
v___x_309_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__0));
v___x_310_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
lean_inc_ref(v_name_302_);
v___x_311_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_311_, 0, v_name_302_);
v___x_312_ = 0;
v___x_313_ = lean_box(0);
v___x_314_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2));
v___x_315_ = lean_box(0);
v___x_316_ = lean_unsigned_to_nat(0u);
lean_inc(v_fi_304_);
v___x_317_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_317_, 0, v_fi_304_);
lean_ctor_set(v___x_317_, 1, v___x_313_);
v___x_318_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_319_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
lean_inc(v_fo_305_);
v___x_320_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_320_, 0, v___x_309_);
lean_ctor_set(v___x_320_, 1, v___x_310_);
lean_ctor_set(v___x_320_, 2, v___x_311_);
lean_ctor_set(v___x_320_, 3, v_fi_304_);
lean_ctor_set(v___x_320_, 4, v_fo_305_);
lean_ctor_set(v___x_320_, 5, v___x_314_);
lean_ctor_set(v___x_320_, 6, v___x_315_);
lean_ctor_set(v___x_320_, 7, v___x_315_);
lean_ctor_set(v___x_320_, 8, v___x_315_);
lean_ctor_set(v___x_320_, 9, v___x_310_);
lean_ctor_set(v___x_320_, 10, v___x_315_);
lean_ctor_set(v___x_320_, 11, v___x_315_);
lean_ctor_set(v___x_320_, 12, v___x_315_);
lean_ctor_set(v___x_320_, 13, v___x_315_);
lean_ctor_set(v___x_320_, 14, v___x_315_);
lean_ctor_set(v___x_320_, 15, v___x_315_);
lean_ctor_set(v___x_320_, 16, v___x_315_);
lean_ctor_set(v___x_320_, 17, v___x_315_);
lean_ctor_set(v___x_320_, 18, v___x_315_);
lean_ctor_set(v___x_320_, 19, v___x_315_);
lean_ctor_set(v___x_320_, 20, v___x_315_);
lean_ctor_set(v___x_320_, 21, v___x_315_);
lean_ctor_set(v___x_320_, 22, v___x_315_);
lean_ctor_set(v___x_320_, 23, v___x_316_);
lean_ctor_set(v___x_320_, 24, v___x_315_);
lean_ctor_set(v___x_320_, 25, v___x_317_);
lean_ctor_set(v___x_320_, 26, v_fo_305_);
lean_ctor_set(v___x_320_, 27, v_name_302_);
lean_ctor_set(v___x_320_, 28, v___x_318_);
lean_ctor_set(v___x_320_, 29, v___x_313_);
lean_ctor_set(v___x_320_, 30, v___x_315_);
lean_ctor_set(v___x_320_, 31, v___x_315_);
lean_ctor_set(v___x_320_, 32, v___x_315_);
lean_ctor_set(v___x_320_, 33, v___x_315_);
lean_ctor_set(v___x_320_, 34, v___x_319_);
lean_ctor_set(v___x_320_, 35, v___x_315_);
lean_ctor_set(v___x_320_, 36, v___x_315_);
lean_ctor_set_uint8(v___x_320_, sizeof(void*)*37, v___x_312_);
lean_ctor_set_uint8(v___x_320_, sizeof(void*)*37 + 1, v___x_312_);
lean_ctor_set_uint8(v___x_320_, sizeof(void*)*37 + 2, v___x_312_);
lean_ctor_set_uint8(v___x_320_, sizeof(void*)*37 + 3, v___x_312_);
lean_ctor_set_uint8(v___x_320_, sizeof(void*)*37 + 4, v___x_312_);
lean_ctor_set_uint8(v___x_320_, sizeof(void*)*37 + 5, v___x_312_);
lean_ctor_set_uint8(v___x_320_, sizeof(void*)*37 + 6, v___x_312_);
lean_ctor_set_uint8(v___x_320_, sizeof(void*)*37 + 7, v___x_312_);
lean_ctor_set_uint8(v___x_320_, sizeof(void*)*37 + 8, v___x_312_);
v___x_321_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_321_, 0, v_i_303_);
lean_ctor_set(v___x_321_, 1, v___x_313_);
v___x_322_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_322_, 0, v_sigma_306_);
v___x_323_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_323_, 0, v_mu_307_);
lean_inc_ref(v___x_323_);
v___x_324_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_324_, 0, v___x_322_);
lean_ctor_set(v___x_324_, 1, v___x_323_);
lean_ctor_set(v___x_324_, 2, v___x_323_);
v___x_325_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_325_, 0, v___x_324_);
v___x_326_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions));
v___x_327_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5));
v___x_328_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_328_, 0, v_exact_308_);
v___x_329_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_329_, 0, v___x_326_);
lean_ctor_set(v___x_329_, 1, v___x_327_);
lean_ctor_set(v___x_329_, 2, v___x_314_);
lean_ctor_set(v___x_329_, 3, v___x_328_);
lean_ctor_set(v___x_329_, 4, v___x_319_);
lean_ctor_set(v___x_329_, 5, v___x_315_);
v___x_330_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_330_, 0, v___x_320_);
lean_ctor_set(v___x_330_, 1, v___x_321_);
lean_ctor_set(v___x_330_, 2, v___x_325_);
lean_ctor_set(v___x_330_, 3, v___x_329_);
lean_ctor_set(v___x_330_, 4, v___x_315_);
return v___x_330_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1(void){
_start:
{
lean_object* v___x_332_; lean_object* v___x_333_; 
v___x_332_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0);
v___x_333_ = lp_TensorEngine_TensorEngine_Rules_Attn_width(v___x_332_);
return v___x_333_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__3(void){
_start:
{
lean_object* v___x_335_; lean_object* v___x_336_; 
v___x_335_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_336_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_336_, 0, v___x_335_);
return v___x_336_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4(void){
_start:
{
lean_object* v___x_337_; lean_object* v___x_338_; lean_object* v___x_339_; 
v___x_337_ = lean_box(0);
v___x_338_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_339_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_339_, 0, v___x_338_);
lean_ctor_set(v___x_339_, 1, v___x_337_);
return v___x_339_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm(lean_object* v_name_350_, lean_object* v_i_351_){
_start:
{
lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; lean_object* v___x_355_; lean_object* v___x_356_; uint8_t v___x_357_; lean_object* v___x_358_; lean_object* v___x_359_; lean_object* v___x_360_; lean_object* v___x_361_; lean_object* v___x_362_; lean_object* v___x_363_; lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; lean_object* v___x_367_; lean_object* v___x_368_; lean_object* v___x_369_; 
v___x_352_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__0));
v___x_353_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
lean_inc_ref(v_name_350_);
v___x_354_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_354_, 0, v_name_350_);
v___x_355_ = lean_box(0);
v___x_356_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_357_ = 0;
v___x_358_ = lean_box(0);
v___x_359_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__2));
v___x_360_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__3, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__3);
v___x_361_ = lean_unsigned_to_nat(0u);
v___x_362_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4);
v___x_363_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_364_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_365_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_365_, 0, v___x_352_);
lean_ctor_set(v___x_365_, 1, v___x_353_);
lean_ctor_set(v___x_365_, 2, v___x_354_);
lean_ctor_set(v___x_365_, 3, v___x_355_);
lean_ctor_set(v___x_365_, 4, v___x_356_);
lean_ctor_set(v___x_365_, 5, v___x_358_);
lean_ctor_set(v___x_365_, 6, v___x_358_);
lean_ctor_set(v___x_365_, 7, v___x_358_);
lean_ctor_set(v___x_365_, 8, v___x_358_);
lean_ctor_set(v___x_365_, 9, v___x_359_);
lean_ctor_set(v___x_365_, 10, v___x_360_);
lean_ctor_set(v___x_365_, 11, v___x_358_);
lean_ctor_set(v___x_365_, 12, v___x_358_);
lean_ctor_set(v___x_365_, 13, v___x_358_);
lean_ctor_set(v___x_365_, 14, v___x_358_);
lean_ctor_set(v___x_365_, 15, v___x_358_);
lean_ctor_set(v___x_365_, 16, v___x_358_);
lean_ctor_set(v___x_365_, 17, v___x_358_);
lean_ctor_set(v___x_365_, 18, v___x_358_);
lean_ctor_set(v___x_365_, 19, v___x_358_);
lean_ctor_set(v___x_365_, 20, v___x_358_);
lean_ctor_set(v___x_365_, 21, v___x_358_);
lean_ctor_set(v___x_365_, 22, v___x_358_);
lean_ctor_set(v___x_365_, 23, v___x_361_);
lean_ctor_set(v___x_365_, 24, v___x_358_);
lean_ctor_set(v___x_365_, 25, v___x_362_);
lean_ctor_set(v___x_365_, 26, v___x_356_);
lean_ctor_set(v___x_365_, 27, v_name_350_);
lean_ctor_set(v___x_365_, 28, v___x_363_);
lean_ctor_set(v___x_365_, 29, v___x_355_);
lean_ctor_set(v___x_365_, 30, v___x_358_);
lean_ctor_set(v___x_365_, 31, v___x_358_);
lean_ctor_set(v___x_365_, 32, v___x_358_);
lean_ctor_set(v___x_365_, 33, v___x_358_);
lean_ctor_set(v___x_365_, 34, v___x_364_);
lean_ctor_set(v___x_365_, 35, v___x_358_);
lean_ctor_set(v___x_365_, 36, v___x_358_);
lean_ctor_set_uint8(v___x_365_, sizeof(void*)*37, v___x_357_);
lean_ctor_set_uint8(v___x_365_, sizeof(void*)*37 + 1, v___x_357_);
lean_ctor_set_uint8(v___x_365_, sizeof(void*)*37 + 2, v___x_357_);
lean_ctor_set_uint8(v___x_365_, sizeof(void*)*37 + 3, v___x_357_);
lean_ctor_set_uint8(v___x_365_, sizeof(void*)*37 + 4, v___x_357_);
lean_ctor_set_uint8(v___x_365_, sizeof(void*)*37 + 5, v___x_357_);
lean_ctor_set_uint8(v___x_365_, sizeof(void*)*37 + 6, v___x_357_);
lean_ctor_set_uint8(v___x_365_, sizeof(void*)*37 + 7, v___x_357_);
lean_ctor_set_uint8(v___x_365_, sizeof(void*)*37 + 8, v___x_357_);
v___x_366_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_366_, 0, v_i_351_);
lean_ctor_set(v___x_366_, 1, v___x_355_);
v___x_367_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__6));
v___x_368_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__7));
v___x_369_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_369_, 0, v___x_365_);
lean_ctor_set(v___x_369_, 1, v___x_366_);
lean_ctor_set(v___x_369_, 2, v___x_367_);
lean_ctor_set(v___x_369_, 3, v___x_368_);
lean_ctor_set(v___x_369_, 4, v___x_358_);
return v___x_369_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__0(void){
_start:
{
lean_object* v___x_370_; lean_object* v___x_371_; lean_object* v___x_372_; lean_object* v___x_373_; lean_object* v___x_374_; 
v___x_370_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_371_ = lean_box(0);
v___x_372_ = lean_unsigned_to_nat(0u);
v___x_373_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__0));
v___x_374_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_373_, v___x_372_, v___x_371_, v___x_370_, v___x_371_, v___x_371_, v___x_371_);
return v___x_374_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__1(void){
_start:
{
lean_object* v___x_375_; lean_object* v___x_376_; lean_object* v___x_377_; 
v___x_375_ = lean_unsigned_to_nat(1u);
v___x_376_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__2));
v___x_377_ = lp_TensorEngine_TensorEngine_Rules_Attn_norm(v___x_376_, v___x_375_);
return v___x_377_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2(void){
_start:
{
lean_object* v___x_378_; lean_object* v___x_379_; 
v___x_378_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8);
v___x_379_ = lp_TensorEngine_TensorEngine_Rules_Attn_width(v___x_378_);
return v___x_379_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3(void){
_start:
{
lean_object* v___x_380_; lean_object* v___x_381_; 
v___x_380_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6);
v___x_381_ = lp_TensorEngine_TensorEngine_Rules_Attn_width(v___x_380_);
return v___x_381_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__4(void){
_start:
{
lean_object* v___x_382_; lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; lean_object* v___x_386_; lean_object* v___x_387_; lean_object* v___x_388_; 
v___x_382_ = lean_box(0);
v___x_383_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3);
v___x_384_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2);
v___x_385_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_386_ = lean_unsigned_to_nat(2u);
v___x_387_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__4));
v___x_388_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_387_, v___x_386_, v___x_385_, v___x_385_, v___x_384_, v___x_383_, v___x_382_);
return v___x_388_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__5(void){
_start:
{
lean_object* v___x_389_; lean_object* v___x_390_; lean_object* v___x_391_; lean_object* v___x_392_; lean_object* v___x_393_; lean_object* v___x_394_; lean_object* v___x_395_; 
v___x_389_ = lean_box(0);
v___x_390_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3);
v___x_391_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2);
v___x_392_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_393_ = lean_unsigned_to_nat(2u);
v___x_394_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__6));
v___x_395_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_394_, v___x_393_, v___x_392_, v___x_392_, v___x_391_, v___x_390_, v___x_389_);
return v___x_395_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__6(void){
_start:
{
lean_object* v___x_396_; lean_object* v___x_397_; lean_object* v___x_398_; lean_object* v___x_399_; lean_object* v___x_400_; lean_object* v___x_401_; lean_object* v___x_402_; 
v___x_396_ = lean_box(0);
v___x_397_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3);
v___x_398_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2);
v___x_399_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_400_ = lean_unsigned_to_nat(2u);
v___x_401_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__8));
v___x_402_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_401_, v___x_400_, v___x_399_, v___x_399_, v___x_398_, v___x_397_, v___x_396_);
return v___x_402_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__8(void){
_start:
{
lean_object* v___x_404_; lean_object* v___x_405_; 
v___x_404_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0);
v___x_405_ = lp_TensorEngine_TensorEngine_Rules_Attn_seq(v___x_404_);
return v___x_405_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9(void){
_start:
{
lean_object* v___x_406_; lean_object* v___x_407_; 
v___x_406_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__8);
v___x_407_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_407_, 0, v___x_406_);
return v___x_407_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10(void){
_start:
{
lean_object* v___x_408_; lean_object* v___x_409_; lean_object* v___x_410_; 
v___x_408_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4);
v___x_409_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_410_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_410_, 0, v___x_409_);
lean_ctor_set(v___x_410_, 1, v___x_408_);
return v___x_410_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__12(void){
_start:
{
lean_object* v___x_412_; lean_object* v___x_413_; lean_object* v___x_414_; lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_417_; lean_object* v___x_418_; lean_object* v___x_419_; uint8_t v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; 
v___x_412_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_413_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_414_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__11));
v___x_415_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_416_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10);
v___x_417_ = lean_unsigned_to_nat(0u);
v___x_418_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9);
v___x_419_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2));
v___x_420_ = 0;
v___x_421_ = lean_box(0);
v___x_422_ = lean_box(0);
v___x_423_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_424_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__7));
v___x_425_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_425_, 0, v___x_424_);
lean_ctor_set(v___x_425_, 1, v___x_423_);
lean_ctor_set(v___x_425_, 2, v___x_422_);
lean_ctor_set(v___x_425_, 3, v___x_421_);
lean_ctor_set(v___x_425_, 4, v___x_421_);
lean_ctor_set(v___x_425_, 5, v___x_422_);
lean_ctor_set(v___x_425_, 6, v___x_422_);
lean_ctor_set(v___x_425_, 7, v___x_422_);
lean_ctor_set(v___x_425_, 8, v___x_422_);
lean_ctor_set(v___x_425_, 9, v___x_423_);
lean_ctor_set(v___x_425_, 10, v___x_419_);
lean_ctor_set(v___x_425_, 11, v___x_418_);
lean_ctor_set(v___x_425_, 12, v___x_422_);
lean_ctor_set(v___x_425_, 13, v___x_422_);
lean_ctor_set(v___x_425_, 14, v___x_422_);
lean_ctor_set(v___x_425_, 15, v___x_422_);
lean_ctor_set(v___x_425_, 16, v___x_422_);
lean_ctor_set(v___x_425_, 17, v___x_422_);
lean_ctor_set(v___x_425_, 18, v___x_422_);
lean_ctor_set(v___x_425_, 19, v___x_422_);
lean_ctor_set(v___x_425_, 20, v___x_422_);
lean_ctor_set(v___x_425_, 21, v___x_422_);
lean_ctor_set(v___x_425_, 22, v___x_422_);
lean_ctor_set(v___x_425_, 23, v___x_417_);
lean_ctor_set(v___x_425_, 24, v___x_422_);
lean_ctor_set(v___x_425_, 25, v___x_416_);
lean_ctor_set(v___x_425_, 26, v___x_415_);
lean_ctor_set(v___x_425_, 27, v___x_414_);
lean_ctor_set(v___x_425_, 28, v___x_413_);
lean_ctor_set(v___x_425_, 29, v___x_421_);
lean_ctor_set(v___x_425_, 30, v___x_422_);
lean_ctor_set(v___x_425_, 31, v___x_422_);
lean_ctor_set(v___x_425_, 32, v___x_422_);
lean_ctor_set(v___x_425_, 33, v___x_422_);
lean_ctor_set(v___x_425_, 34, v___x_412_);
lean_ctor_set(v___x_425_, 35, v___x_422_);
lean_ctor_set(v___x_425_, 36, v___x_422_);
lean_ctor_set_uint8(v___x_425_, sizeof(void*)*37, v___x_420_);
lean_ctor_set_uint8(v___x_425_, sizeof(void*)*37 + 1, v___x_420_);
lean_ctor_set_uint8(v___x_425_, sizeof(void*)*37 + 2, v___x_420_);
lean_ctor_set_uint8(v___x_425_, sizeof(void*)*37 + 3, v___x_420_);
lean_ctor_set_uint8(v___x_425_, sizeof(void*)*37 + 4, v___x_420_);
lean_ctor_set_uint8(v___x_425_, sizeof(void*)*37 + 5, v___x_420_);
lean_ctor_set_uint8(v___x_425_, sizeof(void*)*37 + 6, v___x_420_);
lean_ctor_set_uint8(v___x_425_, sizeof(void*)*37 + 7, v___x_420_);
lean_ctor_set_uint8(v___x_425_, sizeof(void*)*37 + 8, v___x_420_);
return v___x_425_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__16(void){
_start:
{
lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; lean_object* v___x_442_; 
v___x_438_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__15));
v___x_439_ = lean_box(0);
v___x_440_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__14));
v___x_441_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__12, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__12);
v___x_442_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_442_, 0, v___x_441_);
lean_ctor_set(v___x_442_, 1, v___x_440_);
lean_ctor_set(v___x_442_, 2, v___x_439_);
lean_ctor_set(v___x_442_, 3, v___x_438_);
lean_ctor_set(v___x_442_, 4, v___x_439_);
return v___x_442_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__19(void){
_start:
{
lean_object* v___x_445_; lean_object* v___x_446_; lean_object* v___x_447_; lean_object* v___x_448_; lean_object* v___x_449_; lean_object* v___x_450_; lean_object* v___x_451_; uint8_t v___x_452_; lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_456_; lean_object* v___x_457_; 
v___x_445_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_446_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_447_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__18));
v___x_448_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_449_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4);
v___x_450_ = lean_unsigned_to_nat(0u);
v___x_451_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9);
v___x_452_ = 0;
v___x_453_ = lean_box(0);
v___x_454_ = lean_box(0);
v___x_455_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_456_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__17));
v___x_457_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_457_, 0, v___x_456_);
lean_ctor_set(v___x_457_, 1, v___x_455_);
lean_ctor_set(v___x_457_, 2, v___x_454_);
lean_ctor_set(v___x_457_, 3, v___x_453_);
lean_ctor_set(v___x_457_, 4, v___x_453_);
lean_ctor_set(v___x_457_, 5, v___x_454_);
lean_ctor_set(v___x_457_, 6, v___x_454_);
lean_ctor_set(v___x_457_, 7, v___x_454_);
lean_ctor_set(v___x_457_, 8, v___x_454_);
lean_ctor_set(v___x_457_, 9, v___x_455_);
lean_ctor_set(v___x_457_, 10, v___x_454_);
lean_ctor_set(v___x_457_, 11, v___x_451_);
lean_ctor_set(v___x_457_, 12, v___x_454_);
lean_ctor_set(v___x_457_, 13, v___x_454_);
lean_ctor_set(v___x_457_, 14, v___x_454_);
lean_ctor_set(v___x_457_, 15, v___x_454_);
lean_ctor_set(v___x_457_, 16, v___x_454_);
lean_ctor_set(v___x_457_, 17, v___x_454_);
lean_ctor_set(v___x_457_, 18, v___x_454_);
lean_ctor_set(v___x_457_, 19, v___x_454_);
lean_ctor_set(v___x_457_, 20, v___x_454_);
lean_ctor_set(v___x_457_, 21, v___x_454_);
lean_ctor_set(v___x_457_, 22, v___x_454_);
lean_ctor_set(v___x_457_, 23, v___x_450_);
lean_ctor_set(v___x_457_, 24, v___x_454_);
lean_ctor_set(v___x_457_, 25, v___x_449_);
lean_ctor_set(v___x_457_, 26, v___x_448_);
lean_ctor_set(v___x_457_, 27, v___x_447_);
lean_ctor_set(v___x_457_, 28, v___x_446_);
lean_ctor_set(v___x_457_, 29, v___x_453_);
lean_ctor_set(v___x_457_, 30, v___x_454_);
lean_ctor_set(v___x_457_, 31, v___x_454_);
lean_ctor_set(v___x_457_, 32, v___x_454_);
lean_ctor_set(v___x_457_, 33, v___x_454_);
lean_ctor_set(v___x_457_, 34, v___x_445_);
lean_ctor_set(v___x_457_, 35, v___x_454_);
lean_ctor_set(v___x_457_, 36, v___x_454_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37, v___x_452_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 1, v___x_452_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 2, v___x_452_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 3, v___x_452_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 4, v___x_452_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 5, v___x_452_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 6, v___x_452_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 7, v___x_452_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 8, v___x_452_);
return v___x_457_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__22(void){
_start:
{
lean_object* v___x_467_; lean_object* v___x_468_; lean_object* v___x_469_; lean_object* v___x_470_; lean_object* v___x_471_; 
v___x_467_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__21));
v___x_468_ = lean_box(0);
v___x_469_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__20));
v___x_470_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__19, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__19);
v___x_471_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_471_, 0, v___x_470_);
lean_ctor_set(v___x_471_, 1, v___x_469_);
lean_ctor_set(v___x_471_, 2, v___x_468_);
lean_ctor_set(v___x_471_, 3, v___x_467_);
lean_ctor_set(v___x_471_, 4, v___x_468_);
return v___x_471_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__25(void){
_start:
{
lean_object* v___x_474_; lean_object* v___x_475_; lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; lean_object* v___x_479_; lean_object* v___x_480_; uint8_t v___x_481_; lean_object* v___x_482_; lean_object* v___x_483_; lean_object* v___x_484_; lean_object* v___x_485_; lean_object* v___x_486_; 
v___x_474_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_475_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_476_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__24));
v___x_477_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_478_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10);
v___x_479_ = lean_unsigned_to_nat(0u);
v___x_480_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__9);
v___x_481_ = 0;
v___x_482_ = lean_box(0);
v___x_483_ = lean_box(0);
v___x_484_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_485_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__23));
v___x_486_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_486_, 0, v___x_485_);
lean_ctor_set(v___x_486_, 1, v___x_484_);
lean_ctor_set(v___x_486_, 2, v___x_483_);
lean_ctor_set(v___x_486_, 3, v___x_482_);
lean_ctor_set(v___x_486_, 4, v___x_482_);
lean_ctor_set(v___x_486_, 5, v___x_483_);
lean_ctor_set(v___x_486_, 6, v___x_483_);
lean_ctor_set(v___x_486_, 7, v___x_483_);
lean_ctor_set(v___x_486_, 8, v___x_483_);
lean_ctor_set(v___x_486_, 9, v___x_484_);
lean_ctor_set(v___x_486_, 10, v___x_483_);
lean_ctor_set(v___x_486_, 11, v___x_480_);
lean_ctor_set(v___x_486_, 12, v___x_483_);
lean_ctor_set(v___x_486_, 13, v___x_483_);
lean_ctor_set(v___x_486_, 14, v___x_483_);
lean_ctor_set(v___x_486_, 15, v___x_483_);
lean_ctor_set(v___x_486_, 16, v___x_483_);
lean_ctor_set(v___x_486_, 17, v___x_483_);
lean_ctor_set(v___x_486_, 18, v___x_483_);
lean_ctor_set(v___x_486_, 19, v___x_483_);
lean_ctor_set(v___x_486_, 20, v___x_483_);
lean_ctor_set(v___x_486_, 21, v___x_483_);
lean_ctor_set(v___x_486_, 22, v___x_483_);
lean_ctor_set(v___x_486_, 23, v___x_479_);
lean_ctor_set(v___x_486_, 24, v___x_483_);
lean_ctor_set(v___x_486_, 25, v___x_478_);
lean_ctor_set(v___x_486_, 26, v___x_477_);
lean_ctor_set(v___x_486_, 27, v___x_476_);
lean_ctor_set(v___x_486_, 28, v___x_475_);
lean_ctor_set(v___x_486_, 29, v___x_482_);
lean_ctor_set(v___x_486_, 30, v___x_483_);
lean_ctor_set(v___x_486_, 31, v___x_483_);
lean_ctor_set(v___x_486_, 32, v___x_483_);
lean_ctor_set(v___x_486_, 33, v___x_483_);
lean_ctor_set(v___x_486_, 34, v___x_474_);
lean_ctor_set(v___x_486_, 35, v___x_483_);
lean_ctor_set(v___x_486_, 36, v___x_483_);
lean_ctor_set_uint8(v___x_486_, sizeof(void*)*37, v___x_481_);
lean_ctor_set_uint8(v___x_486_, sizeof(void*)*37 + 1, v___x_481_);
lean_ctor_set_uint8(v___x_486_, sizeof(void*)*37 + 2, v___x_481_);
lean_ctor_set_uint8(v___x_486_, sizeof(void*)*37 + 3, v___x_481_);
lean_ctor_set_uint8(v___x_486_, sizeof(void*)*37 + 4, v___x_481_);
lean_ctor_set_uint8(v___x_486_, sizeof(void*)*37 + 5, v___x_481_);
lean_ctor_set_uint8(v___x_486_, sizeof(void*)*37 + 6, v___x_481_);
lean_ctor_set_uint8(v___x_486_, sizeof(void*)*37 + 7, v___x_481_);
lean_ctor_set_uint8(v___x_486_, sizeof(void*)*37 + 8, v___x_481_);
return v___x_486_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__28(void){
_start:
{
lean_object* v___x_493_; lean_object* v___x_494_; 
v___x_493_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6);
v___x_494_ = lp_TensorEngine_TensorEngine_Rules_Attn_seq(v___x_493_);
return v___x_494_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__29(void){
_start:
{
lean_object* v___x_495_; lean_object* v___x_496_; 
v___x_495_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__28, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__28);
v___x_496_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_496_, 0, v___x_495_);
return v___x_496_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__30(void){
_start:
{
lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; lean_object* v___x_500_; lean_object* v___x_501_; lean_object* v___x_502_; 
v___x_497_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_498_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__29, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__29);
v___x_499_ = lean_box(0);
v___x_500_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5));
v___x_501_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions));
v___x_502_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_502_, 0, v___x_501_);
lean_ctor_set(v___x_502_, 1, v___x_500_);
lean_ctor_set(v___x_502_, 2, v___x_499_);
lean_ctor_set(v___x_502_, 3, v___x_498_);
lean_ctor_set(v___x_502_, 4, v___x_497_);
lean_ctor_set(v___x_502_, 5, v___x_499_);
return v___x_502_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__31(void){
_start:
{
lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; lean_object* v___x_506_; lean_object* v___x_507_; 
v___x_503_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__30, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__30);
v___x_504_ = lean_box(0);
v___x_505_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__27));
v___x_506_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__25, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__25);
v___x_507_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_507_, 0, v___x_506_);
lean_ctor_set(v___x_507_, 1, v___x_505_);
lean_ctor_set(v___x_507_, 2, v___x_504_);
lean_ctor_set(v___x_507_, 3, v___x_503_);
lean_ctor_set(v___x_507_, 4, v___x_504_);
return v___x_507_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__34(void){
_start:
{
lean_object* v___x_510_; lean_object* v___x_511_; lean_object* v___x_512_; lean_object* v___x_513_; lean_object* v___x_514_; lean_object* v___x_515_; uint8_t v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; lean_object* v___x_519_; lean_object* v___x_520_; lean_object* v___x_521_; 
v___x_510_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_511_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_512_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__33));
v___x_513_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_514_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__4);
v___x_515_ = lean_unsigned_to_nat(0u);
v___x_516_ = 0;
v___x_517_ = lean_box(0);
v___x_518_ = lean_box(0);
v___x_519_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_520_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__32));
v___x_521_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_521_, 0, v___x_520_);
lean_ctor_set(v___x_521_, 1, v___x_519_);
lean_ctor_set(v___x_521_, 2, v___x_518_);
lean_ctor_set(v___x_521_, 3, v___x_517_);
lean_ctor_set(v___x_521_, 4, v___x_517_);
lean_ctor_set(v___x_521_, 5, v___x_518_);
lean_ctor_set(v___x_521_, 6, v___x_518_);
lean_ctor_set(v___x_521_, 7, v___x_518_);
lean_ctor_set(v___x_521_, 8, v___x_518_);
lean_ctor_set(v___x_521_, 9, v___x_519_);
lean_ctor_set(v___x_521_, 10, v___x_518_);
lean_ctor_set(v___x_521_, 11, v___x_518_);
lean_ctor_set(v___x_521_, 12, v___x_518_);
lean_ctor_set(v___x_521_, 13, v___x_518_);
lean_ctor_set(v___x_521_, 14, v___x_518_);
lean_ctor_set(v___x_521_, 15, v___x_518_);
lean_ctor_set(v___x_521_, 16, v___x_518_);
lean_ctor_set(v___x_521_, 17, v___x_518_);
lean_ctor_set(v___x_521_, 18, v___x_518_);
lean_ctor_set(v___x_521_, 19, v___x_518_);
lean_ctor_set(v___x_521_, 20, v___x_518_);
lean_ctor_set(v___x_521_, 21, v___x_518_);
lean_ctor_set(v___x_521_, 22, v___x_518_);
lean_ctor_set(v___x_521_, 23, v___x_515_);
lean_ctor_set(v___x_521_, 24, v___x_518_);
lean_ctor_set(v___x_521_, 25, v___x_514_);
lean_ctor_set(v___x_521_, 26, v___x_513_);
lean_ctor_set(v___x_521_, 27, v___x_512_);
lean_ctor_set(v___x_521_, 28, v___x_511_);
lean_ctor_set(v___x_521_, 29, v___x_517_);
lean_ctor_set(v___x_521_, 30, v___x_518_);
lean_ctor_set(v___x_521_, 31, v___x_518_);
lean_ctor_set(v___x_521_, 32, v___x_518_);
lean_ctor_set(v___x_521_, 33, v___x_518_);
lean_ctor_set(v___x_521_, 34, v___x_510_);
lean_ctor_set(v___x_521_, 35, v___x_518_);
lean_ctor_set(v___x_521_, 36, v___x_518_);
lean_ctor_set_uint8(v___x_521_, sizeof(void*)*37, v___x_516_);
lean_ctor_set_uint8(v___x_521_, sizeof(void*)*37 + 1, v___x_516_);
lean_ctor_set_uint8(v___x_521_, sizeof(void*)*37 + 2, v___x_516_);
lean_ctor_set_uint8(v___x_521_, sizeof(void*)*37 + 3, v___x_516_);
lean_ctor_set_uint8(v___x_521_, sizeof(void*)*37 + 4, v___x_516_);
lean_ctor_set_uint8(v___x_521_, sizeof(void*)*37 + 5, v___x_516_);
lean_ctor_set_uint8(v___x_521_, sizeof(void*)*37 + 6, v___x_516_);
lean_ctor_set_uint8(v___x_521_, sizeof(void*)*37 + 7, v___x_516_);
lean_ctor_set_uint8(v___x_521_, sizeof(void*)*37 + 8, v___x_516_);
return v___x_521_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__36(void){
_start:
{
lean_object* v___x_525_; lean_object* v___x_526_; 
v___x_525_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8);
v___x_526_ = lp_TensorEngine_TensorEngine_Rules_Attn_seq(v___x_525_);
return v___x_526_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__37(void){
_start:
{
lean_object* v___x_527_; lean_object* v___x_528_; 
v___x_527_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__36, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__36_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__36);
v___x_528_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_528_, 0, v___x_527_);
return v___x_528_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__38(void){
_start:
{
lean_object* v___x_529_; lean_object* v___x_530_; lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; lean_object* v___x_534_; 
v___x_529_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_530_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__37, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__37_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__37);
v___x_531_ = lean_box(0);
v___x_532_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5));
v___x_533_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions));
v___x_534_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_534_, 0, v___x_533_);
lean_ctor_set(v___x_534_, 1, v___x_532_);
lean_ctor_set(v___x_534_, 2, v___x_531_);
lean_ctor_set(v___x_534_, 3, v___x_530_);
lean_ctor_set(v___x_534_, 4, v___x_529_);
lean_ctor_set(v___x_534_, 5, v___x_531_);
return v___x_534_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__39(void){
_start:
{
lean_object* v___x_535_; lean_object* v___x_536_; lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; 
v___x_535_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__38, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__38_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__38);
v___x_536_ = lean_box(0);
v___x_537_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__35));
v___x_538_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__34, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__34);
v___x_539_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_539_, 0, v___x_538_);
lean_ctor_set(v___x_539_, 1, v___x_537_);
lean_ctor_set(v___x_539_, 2, v___x_536_);
lean_ctor_set(v___x_539_, 3, v___x_535_);
lean_ctor_set(v___x_539_, 4, v___x_536_);
return v___x_539_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__40(void){
_start:
{
lean_object* v___x_540_; lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_544_; lean_object* v___x_545_; lean_object* v___x_546_; 
v___x_540_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__36, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__36_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__36);
v___x_541_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3);
v___x_542_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__2);
v___x_543_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_544_ = lean_unsigned_to_nat(9u);
v___x_545_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__10));
v___x_546_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_545_, v___x_544_, v___x_543_, v___x_543_, v___x_542_, v___x_541_, v___x_540_);
return v___x_546_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__43(void){
_start:
{
lean_object* v___x_549_; lean_object* v___x_550_; lean_object* v___x_551_; lean_object* v___x_552_; lean_object* v___x_553_; lean_object* v___x_554_; uint8_t v___x_555_; lean_object* v___x_556_; lean_object* v___x_557_; lean_object* v___x_558_; lean_object* v___x_559_; lean_object* v___x_560_; 
v___x_549_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_550_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_551_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__42));
v___x_552_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_553_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__10);
v___x_554_ = lean_unsigned_to_nat(0u);
v___x_555_ = 0;
v___x_556_ = lean_box(0);
v___x_557_ = lean_box(0);
v___x_558_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_559_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__41));
v___x_560_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_560_, 0, v___x_559_);
lean_ctor_set(v___x_560_, 1, v___x_558_);
lean_ctor_set(v___x_560_, 2, v___x_557_);
lean_ctor_set(v___x_560_, 3, v___x_556_);
lean_ctor_set(v___x_560_, 4, v___x_556_);
lean_ctor_set(v___x_560_, 5, v___x_557_);
lean_ctor_set(v___x_560_, 6, v___x_557_);
lean_ctor_set(v___x_560_, 7, v___x_557_);
lean_ctor_set(v___x_560_, 8, v___x_557_);
lean_ctor_set(v___x_560_, 9, v___x_558_);
lean_ctor_set(v___x_560_, 10, v___x_557_);
lean_ctor_set(v___x_560_, 11, v___x_557_);
lean_ctor_set(v___x_560_, 12, v___x_557_);
lean_ctor_set(v___x_560_, 13, v___x_557_);
lean_ctor_set(v___x_560_, 14, v___x_557_);
lean_ctor_set(v___x_560_, 15, v___x_557_);
lean_ctor_set(v___x_560_, 16, v___x_557_);
lean_ctor_set(v___x_560_, 17, v___x_557_);
lean_ctor_set(v___x_560_, 18, v___x_557_);
lean_ctor_set(v___x_560_, 19, v___x_557_);
lean_ctor_set(v___x_560_, 20, v___x_557_);
lean_ctor_set(v___x_560_, 21, v___x_557_);
lean_ctor_set(v___x_560_, 22, v___x_557_);
lean_ctor_set(v___x_560_, 23, v___x_554_);
lean_ctor_set(v___x_560_, 24, v___x_557_);
lean_ctor_set(v___x_560_, 25, v___x_553_);
lean_ctor_set(v___x_560_, 26, v___x_552_);
lean_ctor_set(v___x_560_, 27, v___x_551_);
lean_ctor_set(v___x_560_, 28, v___x_550_);
lean_ctor_set(v___x_560_, 29, v___x_556_);
lean_ctor_set(v___x_560_, 30, v___x_557_);
lean_ctor_set(v___x_560_, 31, v___x_557_);
lean_ctor_set(v___x_560_, 32, v___x_557_);
lean_ctor_set(v___x_560_, 33, v___x_557_);
lean_ctor_set(v___x_560_, 34, v___x_549_);
lean_ctor_set(v___x_560_, 35, v___x_557_);
lean_ctor_set(v___x_560_, 36, v___x_557_);
lean_ctor_set_uint8(v___x_560_, sizeof(void*)*37, v___x_555_);
lean_ctor_set_uint8(v___x_560_, sizeof(void*)*37 + 1, v___x_555_);
lean_ctor_set_uint8(v___x_560_, sizeof(void*)*37 + 2, v___x_555_);
lean_ctor_set_uint8(v___x_560_, sizeof(void*)*37 + 3, v___x_555_);
lean_ctor_set_uint8(v___x_560_, sizeof(void*)*37 + 4, v___x_555_);
lean_ctor_set_uint8(v___x_560_, sizeof(void*)*37 + 5, v___x_555_);
lean_ctor_set_uint8(v___x_560_, sizeof(void*)*37 + 6, v___x_555_);
lean_ctor_set_uint8(v___x_560_, sizeof(void*)*37 + 7, v___x_555_);
lean_ctor_set_uint8(v___x_560_, sizeof(void*)*37 + 8, v___x_555_);
return v___x_560_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__46(void){
_start:
{
lean_object* v___x_567_; lean_object* v___x_568_; lean_object* v___x_569_; lean_object* v___x_570_; lean_object* v___x_571_; 
v___x_567_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__21));
v___x_568_ = lean_box(0);
v___x_569_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__45));
v___x_570_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__43, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__43_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__43);
v___x_571_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_571_, 0, v___x_570_);
lean_ctor_set(v___x_571_, 1, v___x_569_);
lean_ctor_set(v___x_571_, 2, v___x_568_);
lean_ctor_set(v___x_571_, 3, v___x_567_);
lean_ctor_set(v___x_571_, 4, v___x_568_);
return v___x_571_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__47(void){
_start:
{
lean_object* v___x_572_; lean_object* v___x_573_; lean_object* v___x_574_; 
v___x_572_ = lean_unsigned_to_nat(11u);
v___x_573_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__12));
v___x_574_ = lp_TensorEngine_TensorEngine_Rules_Attn_norm(v___x_573_, v___x_572_);
return v___x_574_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__48(void){
_start:
{
lean_object* v___x_575_; lean_object* v___x_576_; lean_object* v___x_577_; lean_object* v___x_578_; lean_object* v___x_579_; lean_object* v___x_580_; 
v___x_575_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__3);
v___x_576_ = lean_box(0);
v___x_577_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__1);
v___x_578_ = lean_unsigned_to_nat(12u);
v___x_579_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__14));
v___x_580_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_579_, v___x_578_, v___x_577_, v___x_576_, v___x_575_, v___x_575_, v___x_576_);
return v___x_580_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__49(void){
_start:
{
lean_object* v___x_581_; lean_object* v___x_582_; lean_object* v___x_583_; 
v___x_581_ = lean_box(0);
v___x_582_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__48, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__48_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__48);
v___x_583_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_583_, 0, v___x_582_);
lean_ctor_set(v___x_583_, 1, v___x_581_);
return v___x_583_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__50(void){
_start:
{
lean_object* v___x_584_; lean_object* v___x_585_; lean_object* v___x_586_; 
v___x_584_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__49, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__49_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__49);
v___x_585_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__47, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__47_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__47);
v___x_586_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_586_, 0, v___x_585_);
lean_ctor_set(v___x_586_, 1, v___x_584_);
return v___x_586_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__51(void){
_start:
{
lean_object* v___x_587_; lean_object* v___x_588_; lean_object* v___x_589_; 
v___x_587_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__50, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__50_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__50);
v___x_588_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__46, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__46_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__46);
v___x_589_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_589_, 0, v___x_588_);
lean_ctor_set(v___x_589_, 1, v___x_587_);
return v___x_589_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__52(void){
_start:
{
lean_object* v___x_590_; lean_object* v___x_591_; lean_object* v___x_592_; 
v___x_590_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__51, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__51_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__51);
v___x_591_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__40, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__40);
v___x_592_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_592_, 0, v___x_591_);
lean_ctor_set(v___x_592_, 1, v___x_590_);
return v___x_592_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__53(void){
_start:
{
lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v___x_595_; 
v___x_593_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__52, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__52_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__52);
v___x_594_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__39, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__39_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__39);
v___x_595_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_595_, 0, v___x_594_);
lean_ctor_set(v___x_595_, 1, v___x_593_);
return v___x_595_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__54(void){
_start:
{
lean_object* v___x_596_; lean_object* v___x_597_; lean_object* v___x_598_; 
v___x_596_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__53, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__53_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__53);
v___x_597_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__31, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__31);
v___x_598_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_598_, 0, v___x_597_);
lean_ctor_set(v___x_598_, 1, v___x_596_);
return v___x_598_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__55(void){
_start:
{
lean_object* v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; 
v___x_599_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__54, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__54_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__54);
v___x_600_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__22, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__22);
v___x_601_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_601_, 0, v___x_600_);
lean_ctor_set(v___x_601_, 1, v___x_599_);
return v___x_601_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__56(void){
_start:
{
lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; 
v___x_602_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__55, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__55_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__55);
v___x_603_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__16, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__16);
v___x_604_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_604_, 0, v___x_603_);
lean_ctor_set(v___x_604_, 1, v___x_602_);
return v___x_604_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__57(void){
_start:
{
lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; 
v___x_605_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__56, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__56_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__56);
v___x_606_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__6);
v___x_607_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_607_, 0, v___x_606_);
lean_ctor_set(v___x_607_, 1, v___x_605_);
return v___x_607_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__58(void){
_start:
{
lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; 
v___x_608_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__57, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__57_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__57);
v___x_609_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__5, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__5);
v___x_610_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_610_, 0, v___x_609_);
lean_ctor_set(v___x_610_, 1, v___x_608_);
return v___x_610_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__59(void){
_start:
{
lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; 
v___x_611_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__58, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__58_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__58);
v___x_612_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__4, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__4);
v___x_613_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_613_, 0, v___x_612_);
lean_ctor_set(v___x_613_, 1, v___x_611_);
return v___x_613_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__60(void){
_start:
{
lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; 
v___x_614_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__59, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__59_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__59);
v___x_615_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__1);
v___x_616_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_616_, 0, v___x_615_);
lean_ctor_set(v___x_616_, 1, v___x_614_);
return v___x_616_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__61(void){
_start:
{
lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; 
v___x_617_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__60, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__60_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__60);
v___x_618_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__0);
v___x_619_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_619_, 0, v___x_618_);
lean_ctor_set(v___x_619_, 1, v___x_617_);
return v___x_619_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops(void){
_start:
{
lean_object* v___x_620_; 
v___x_620_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__61, &lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__61_once, _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__61);
return v___x_620_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_linear(lean_object* v_name_695_, lean_object* v_i_696_, lean_object* v_fi_697_, lean_object* v_fo_698_, lean_object* v_sigma_699_, lean_object* v_mu_700_){
_start:
{
lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; uint8_t v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; lean_object* v___x_719_; 
v___x_701_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__0));
v___x_702_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
lean_inc_ref(v_name_695_);
v___x_703_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_703_, 0, v_name_695_);
v___x_704_ = 0;
v___x_705_ = lean_box(0);
v___x_706_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2));
v___x_707_ = lean_box(0);
v___x_708_ = lean_unsigned_to_nat(0u);
lean_inc(v_fi_697_);
v___x_709_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_709_, 0, v_fi_697_);
lean_ctor_set(v___x_709_, 1, v___x_705_);
v___x_710_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_711_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
lean_inc(v_fo_698_);
v___x_712_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_712_, 0, v___x_701_);
lean_ctor_set(v___x_712_, 1, v___x_702_);
lean_ctor_set(v___x_712_, 2, v___x_703_);
lean_ctor_set(v___x_712_, 3, v_fi_697_);
lean_ctor_set(v___x_712_, 4, v_fo_698_);
lean_ctor_set(v___x_712_, 5, v___x_706_);
lean_ctor_set(v___x_712_, 6, v___x_707_);
lean_ctor_set(v___x_712_, 7, v___x_707_);
lean_ctor_set(v___x_712_, 8, v___x_707_);
lean_ctor_set(v___x_712_, 9, v___x_702_);
lean_ctor_set(v___x_712_, 10, v___x_707_);
lean_ctor_set(v___x_712_, 11, v___x_707_);
lean_ctor_set(v___x_712_, 12, v___x_707_);
lean_ctor_set(v___x_712_, 13, v___x_707_);
lean_ctor_set(v___x_712_, 14, v___x_707_);
lean_ctor_set(v___x_712_, 15, v___x_707_);
lean_ctor_set(v___x_712_, 16, v___x_707_);
lean_ctor_set(v___x_712_, 17, v___x_707_);
lean_ctor_set(v___x_712_, 18, v___x_707_);
lean_ctor_set(v___x_712_, 19, v___x_707_);
lean_ctor_set(v___x_712_, 20, v___x_707_);
lean_ctor_set(v___x_712_, 21, v___x_707_);
lean_ctor_set(v___x_712_, 22, v___x_707_);
lean_ctor_set(v___x_712_, 23, v___x_708_);
lean_ctor_set(v___x_712_, 24, v___x_707_);
lean_ctor_set(v___x_712_, 25, v___x_709_);
lean_ctor_set(v___x_712_, 26, v_fo_698_);
lean_ctor_set(v___x_712_, 27, v_name_695_);
lean_ctor_set(v___x_712_, 28, v___x_710_);
lean_ctor_set(v___x_712_, 29, v___x_705_);
lean_ctor_set(v___x_712_, 30, v___x_707_);
lean_ctor_set(v___x_712_, 31, v___x_707_);
lean_ctor_set(v___x_712_, 32, v___x_707_);
lean_ctor_set(v___x_712_, 33, v___x_707_);
lean_ctor_set(v___x_712_, 34, v___x_711_);
lean_ctor_set(v___x_712_, 35, v___x_707_);
lean_ctor_set(v___x_712_, 36, v___x_707_);
lean_ctor_set_uint8(v___x_712_, sizeof(void*)*37, v___x_704_);
lean_ctor_set_uint8(v___x_712_, sizeof(void*)*37 + 1, v___x_704_);
lean_ctor_set_uint8(v___x_712_, sizeof(void*)*37 + 2, v___x_704_);
lean_ctor_set_uint8(v___x_712_, sizeof(void*)*37 + 3, v___x_704_);
lean_ctor_set_uint8(v___x_712_, sizeof(void*)*37 + 4, v___x_704_);
lean_ctor_set_uint8(v___x_712_, sizeof(void*)*37 + 5, v___x_704_);
lean_ctor_set_uint8(v___x_712_, sizeof(void*)*37 + 6, v___x_704_);
lean_ctor_set_uint8(v___x_712_, sizeof(void*)*37 + 7, v___x_704_);
lean_ctor_set_uint8(v___x_712_, sizeof(void*)*37 + 8, v___x_704_);
v___x_713_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_713_, 0, v_i_696_);
lean_ctor_set(v___x_713_, 1, v___x_705_);
v___x_714_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_714_, 0, v_sigma_699_);
v___x_715_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_715_, 0, v_mu_700_);
lean_inc_ref(v___x_715_);
v___x_716_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_716_, 0, v___x_714_);
lean_ctor_set(v___x_716_, 1, v___x_715_);
lean_ctor_set(v___x_716_, 2, v___x_715_);
v___x_717_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_717_, 0, v___x_716_);
v___x_718_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_linear___closed__0));
v___x_719_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_719_, 0, v___x_712_);
lean_ctor_set(v___x_719_, 1, v___x_713_);
lean_ctor_set(v___x_719_, 2, v___x_717_);
lean_ctor_set(v___x_719_, 3, v___x_718_);
lean_ctor_set(v___x_719_, 4, v___x_707_);
return v___x_719_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0(void){
_start:
{
lean_object* v___x_720_; lean_object* v___x_721_; 
v___x_720_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0);
v___x_721_ = lp_TensorEngine_TensorEngine_Rules_Deep_width(v___x_720_);
return v___x_721_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1(void){
_start:
{
lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v___x_724_; 
v___x_722_ = lean_box(0);
v___x_723_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_724_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_724_, 0, v___x_723_);
lean_ctor_set(v___x_724_, 1, v___x_722_);
return v___x_724_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_norm(lean_object* v_name_731_, lean_object* v_i_732_, lean_object* v_over_733_, lean_object* v_gs_734_){
_start:
{
lean_object* v___x_735_; lean_object* v___x_736_; lean_object* v___x_737_; lean_object* v___x_738_; uint8_t v___x_739_; lean_object* v___x_740_; lean_object* v___x_741_; lean_object* v___x_742_; lean_object* v___x_743_; lean_object* v___x_744_; lean_object* v___x_745_; lean_object* v___x_746_; lean_object* v___x_747_; lean_object* v___x_748_; lean_object* v___x_749_; lean_object* v___x_750_; lean_object* v___x_751_; lean_object* v___x_752_; 
v___x_735_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__0));
v___x_736_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
lean_inc_ref(v_name_731_);
v___x_737_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_737_, 0, v_name_731_);
v___x_738_ = lean_box(0);
v___x_739_ = 0;
v___x_740_ = lean_box(0);
v___x_741_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__2));
v___x_742_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_742_, 0, v_over_733_);
v___x_743_ = lean_unsigned_to_nat(0u);
v___x_744_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_745_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1);
v___x_746_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_747_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_748_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_748_, 0, v___x_735_);
lean_ctor_set(v___x_748_, 1, v___x_736_);
lean_ctor_set(v___x_748_, 2, v___x_737_);
lean_ctor_set(v___x_748_, 3, v___x_738_);
lean_ctor_set(v___x_748_, 4, v_gs_734_);
lean_ctor_set(v___x_748_, 5, v___x_740_);
lean_ctor_set(v___x_748_, 6, v___x_740_);
lean_ctor_set(v___x_748_, 7, v___x_740_);
lean_ctor_set(v___x_748_, 8, v___x_740_);
lean_ctor_set(v___x_748_, 9, v___x_741_);
lean_ctor_set(v___x_748_, 10, v___x_742_);
lean_ctor_set(v___x_748_, 11, v___x_740_);
lean_ctor_set(v___x_748_, 12, v___x_740_);
lean_ctor_set(v___x_748_, 13, v___x_740_);
lean_ctor_set(v___x_748_, 14, v___x_740_);
lean_ctor_set(v___x_748_, 15, v___x_740_);
lean_ctor_set(v___x_748_, 16, v___x_740_);
lean_ctor_set(v___x_748_, 17, v___x_740_);
lean_ctor_set(v___x_748_, 18, v___x_740_);
lean_ctor_set(v___x_748_, 19, v___x_740_);
lean_ctor_set(v___x_748_, 20, v___x_740_);
lean_ctor_set(v___x_748_, 21, v___x_740_);
lean_ctor_set(v___x_748_, 22, v___x_740_);
lean_ctor_set(v___x_748_, 23, v___x_743_);
lean_ctor_set(v___x_748_, 24, v___x_740_);
lean_ctor_set(v___x_748_, 25, v___x_745_);
lean_ctor_set(v___x_748_, 26, v___x_744_);
lean_ctor_set(v___x_748_, 27, v_name_731_);
lean_ctor_set(v___x_748_, 28, v___x_746_);
lean_ctor_set(v___x_748_, 29, v___x_738_);
lean_ctor_set(v___x_748_, 30, v___x_740_);
lean_ctor_set(v___x_748_, 31, v___x_740_);
lean_ctor_set(v___x_748_, 32, v___x_740_);
lean_ctor_set(v___x_748_, 33, v___x_740_);
lean_ctor_set(v___x_748_, 34, v___x_747_);
lean_ctor_set(v___x_748_, 35, v___x_740_);
lean_ctor_set(v___x_748_, 36, v___x_740_);
lean_ctor_set_uint8(v___x_748_, sizeof(void*)*37, v___x_739_);
lean_ctor_set_uint8(v___x_748_, sizeof(void*)*37 + 1, v___x_739_);
lean_ctor_set_uint8(v___x_748_, sizeof(void*)*37 + 2, v___x_739_);
lean_ctor_set_uint8(v___x_748_, sizeof(void*)*37 + 3, v___x_739_);
lean_ctor_set_uint8(v___x_748_, sizeof(void*)*37 + 4, v___x_739_);
lean_ctor_set_uint8(v___x_748_, sizeof(void*)*37 + 5, v___x_739_);
lean_ctor_set_uint8(v___x_748_, sizeof(void*)*37 + 6, v___x_739_);
lean_ctor_set_uint8(v___x_748_, sizeof(void*)*37 + 7, v___x_739_);
lean_ctor_set_uint8(v___x_748_, sizeof(void*)*37 + 8, v___x_739_);
v___x_749_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_749_, 0, v_i_732_);
lean_ctor_set(v___x_749_, 1, v___x_738_);
v___x_750_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_norm___closed__6));
v___x_751_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__2));
v___x_752_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_752_, 0, v___x_748_);
lean_ctor_set(v___x_752_, 1, v___x_749_);
lean_ctor_set(v___x_752_, 2, v___x_750_);
lean_ctor_set(v___x_752_, 3, v___x_751_);
lean_ctor_set(v___x_752_, 4, v___x_740_);
return v___x_752_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__1(void){
_start:
{
lean_object* v___x_754_; lean_object* v___x_755_; 
v___x_754_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__0);
v___x_755_ = lp_TensorEngine_TensorEngine_Rules_Deep_depth(v___x_754_);
return v___x_755_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__2(void){
_start:
{
lean_object* v___x_756_; lean_object* v___x_757_; 
v___x_756_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__1, &lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__1);
v___x_757_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_757_, 0, v___x_756_);
return v___x_757_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__3(void){
_start:
{
lean_object* v___x_758_; lean_object* v___x_759_; lean_object* v___x_760_; 
v___x_758_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1);
v___x_759_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_760_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_760_, 0, v___x_759_);
lean_ctor_set(v___x_760_, 1, v___x_758_);
return v___x_760_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__4(void){
_start:
{
lean_object* v___x_761_; lean_object* v___x_762_; 
v___x_761_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6);
v___x_762_ = lp_TensorEngine_TensorEngine_Rules_Deep_depth(v___x_761_);
return v___x_762_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__5(void){
_start:
{
lean_object* v___x_763_; lean_object* v___x_764_; 
v___x_763_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__4, &lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__4);
v___x_764_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_764_, 0, v___x_763_);
return v___x_764_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__6(void){
_start:
{
lean_object* v___x_765_; lean_object* v___x_766_; lean_object* v___x_767_; lean_object* v___x_768_; lean_object* v___x_769_; lean_object* v___x_770_; lean_object* v___x_771_; 
v___x_765_ = lean_box(0);
v___x_766_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_767_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2));
v___x_768_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__5, &lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__5);
v___x_769_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5));
v___x_770_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_assumptions));
v___x_771_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_771_, 0, v___x_770_);
lean_ctor_set(v___x_771_, 1, v___x_769_);
lean_ctor_set(v___x_771_, 2, v___x_768_);
lean_ctor_set(v___x_771_, 3, v___x_767_);
lean_ctor_set(v___x_771_, 4, v___x_766_);
lean_ctor_set(v___x_771_, 5, v___x_765_);
return v___x_771_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_residual(lean_object* v_name_775_, lean_object* v_i_776_, lean_object* v_j_777_){
_start:
{
lean_object* v___x_778_; lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; uint8_t v___x_782_; lean_object* v___x_783_; lean_object* v___x_784_; lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_787_; lean_object* v___x_788_; lean_object* v___x_789_; lean_object* v___x_790_; lean_object* v___x_791_; lean_object* v___x_792_; lean_object* v___x_793_; lean_object* v___x_794_; 
v___x_778_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__0));
v___x_779_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_780_ = lean_box(0);
v___x_781_ = lean_box(0);
v___x_782_ = 0;
v___x_783_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__2, &lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__2);
v___x_784_ = lean_unsigned_to_nat(0u);
v___x_785_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_786_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__3, &lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__3);
v___x_787_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_788_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_789_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_789_, 0, v___x_778_);
lean_ctor_set(v___x_789_, 1, v___x_779_);
lean_ctor_set(v___x_789_, 2, v___x_780_);
lean_ctor_set(v___x_789_, 3, v___x_781_);
lean_ctor_set(v___x_789_, 4, v___x_781_);
lean_ctor_set(v___x_789_, 5, v___x_780_);
lean_ctor_set(v___x_789_, 6, v___x_780_);
lean_ctor_set(v___x_789_, 7, v___x_780_);
lean_ctor_set(v___x_789_, 8, v___x_780_);
lean_ctor_set(v___x_789_, 9, v___x_779_);
lean_ctor_set(v___x_789_, 10, v___x_780_);
lean_ctor_set(v___x_789_, 11, v___x_780_);
lean_ctor_set(v___x_789_, 12, v___x_780_);
lean_ctor_set(v___x_789_, 13, v___x_780_);
lean_ctor_set(v___x_789_, 14, v___x_780_);
lean_ctor_set(v___x_789_, 15, v___x_783_);
lean_ctor_set(v___x_789_, 16, v___x_780_);
lean_ctor_set(v___x_789_, 17, v___x_780_);
lean_ctor_set(v___x_789_, 18, v___x_780_);
lean_ctor_set(v___x_789_, 19, v___x_780_);
lean_ctor_set(v___x_789_, 20, v___x_780_);
lean_ctor_set(v___x_789_, 21, v___x_780_);
lean_ctor_set(v___x_789_, 22, v___x_780_);
lean_ctor_set(v___x_789_, 23, v___x_784_);
lean_ctor_set(v___x_789_, 24, v___x_780_);
lean_ctor_set(v___x_789_, 25, v___x_786_);
lean_ctor_set(v___x_789_, 26, v___x_785_);
lean_ctor_set(v___x_789_, 27, v_name_775_);
lean_ctor_set(v___x_789_, 28, v___x_787_);
lean_ctor_set(v___x_789_, 29, v___x_781_);
lean_ctor_set(v___x_789_, 30, v___x_780_);
lean_ctor_set(v___x_789_, 31, v___x_780_);
lean_ctor_set(v___x_789_, 32, v___x_780_);
lean_ctor_set(v___x_789_, 33, v___x_780_);
lean_ctor_set(v___x_789_, 34, v___x_788_);
lean_ctor_set(v___x_789_, 35, v___x_780_);
lean_ctor_set(v___x_789_, 36, v___x_780_);
lean_ctor_set_uint8(v___x_789_, sizeof(void*)*37, v___x_782_);
lean_ctor_set_uint8(v___x_789_, sizeof(void*)*37 + 1, v___x_782_);
lean_ctor_set_uint8(v___x_789_, sizeof(void*)*37 + 2, v___x_782_);
lean_ctor_set_uint8(v___x_789_, sizeof(void*)*37 + 3, v___x_782_);
lean_ctor_set_uint8(v___x_789_, sizeof(void*)*37 + 4, v___x_782_);
lean_ctor_set_uint8(v___x_789_, sizeof(void*)*37 + 5, v___x_782_);
lean_ctor_set_uint8(v___x_789_, sizeof(void*)*37 + 6, v___x_782_);
lean_ctor_set_uint8(v___x_789_, sizeof(void*)*37 + 7, v___x_782_);
lean_ctor_set_uint8(v___x_789_, sizeof(void*)*37 + 8, v___x_782_);
v___x_790_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_790_, 0, v_j_777_);
lean_ctor_set(v___x_790_, 1, v___x_781_);
v___x_791_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_791_, 0, v_i_776_);
lean_ctor_set(v___x_791_, 1, v___x_790_);
v___x_792_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__6, &lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__6);
v___x_793_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__8));
v___x_794_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_794_, 0, v___x_789_);
lean_ctor_set(v___x_794_, 1, v___x_791_);
lean_ctor_set(v___x_794_, 2, v___x_780_);
lean_ctor_set(v___x_794_, 3, v___x_792_);
lean_ctor_set(v___x_794_, 4, v___x_793_);
return v___x_794_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Deep_plain_spec__0(lean_object* v_a_795_, lean_object* v_a_796_){
_start:
{
if (lean_obj_tag(v_a_795_) == 0)
{
lean_object* v___x_797_; 
v___x_797_ = l_List_reverse___redArg(v_a_796_);
return v___x_797_;
}
else
{
lean_object* v_tail_798_; lean_object* v___x_800_; uint8_t v_isShared_801_; uint8_t v_isSharedCheck_807_; 
v_tail_798_ = lean_ctor_get(v_a_795_, 1);
v_isSharedCheck_807_ = !lean_is_exclusive(v_a_795_);
if (v_isSharedCheck_807_ == 0)
{
lean_object* v_unused_808_; 
v_unused_808_ = lean_ctor_get(v_a_795_, 0);
lean_dec(v_unused_808_);
v___x_800_ = v_a_795_;
v_isShared_801_ = v_isSharedCheck_807_;
goto v_resetjp_799_;
}
else
{
lean_inc(v_tail_798_);
lean_dec(v_a_795_);
v___x_800_ = lean_box(0);
v_isShared_801_ = v_isSharedCheck_807_;
goto v_resetjp_799_;
}
v_resetjp_799_:
{
lean_object* v___x_802_; lean_object* v___x_804_; 
v___x_802_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
if (v_isShared_801_ == 0)
{
lean_ctor_set(v___x_800_, 1, v_a_796_);
lean_ctor_set(v___x_800_, 0, v___x_802_);
v___x_804_ = v___x_800_;
goto v_reusejp_803_;
}
else
{
lean_object* v_reuseFailAlloc_806_; 
v_reuseFailAlloc_806_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_806_, 0, v___x_802_);
lean_ctor_set(v_reuseFailAlloc_806_, 1, v_a_796_);
v___x_804_ = v_reuseFailAlloc_806_;
goto v_reusejp_803_;
}
v_reusejp_803_:
{
v_a_795_ = v_tail_798_;
v_a_796_ = v___x_804_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Deep_plain(lean_object* v_kind_809_, lean_object* v_name_810_, lean_object* v_ins_811_, lean_object* v_fn_812_, lean_object* v_over_813_, lean_object* v_keys_814_, lean_object* v_factor_815_){
_start:
{
lean_object* v___x_816_; lean_object* v___x_817_; uint8_t v___x_818_; lean_object* v___x_819_; lean_object* v___x_820_; lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; lean_object* v___x_824_; lean_object* v___x_825_; lean_object* v___x_826_; lean_object* v___x_827_; lean_object* v___x_828_; lean_object* v___x_829_; lean_object* v___x_830_; 
v___x_816_ = lean_box(0);
v___x_817_ = lean_box(0);
v___x_818_ = 0;
v___x_819_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_820_ = lean_unsigned_to_nat(0u);
lean_inc(v_ins_811_);
v___x_821_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Deep_plain_spec__0(v_ins_811_, v___x_817_);
v___x_822_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_823_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_824_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_825_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_825_, 0, v_kind_809_);
lean_ctor_set(v___x_825_, 1, v_fn_812_);
lean_ctor_set(v___x_825_, 2, v___x_816_);
lean_ctor_set(v___x_825_, 3, v___x_817_);
lean_ctor_set(v___x_825_, 4, v___x_817_);
lean_ctor_set(v___x_825_, 5, v___x_816_);
lean_ctor_set(v___x_825_, 6, v___x_816_);
lean_ctor_set(v___x_825_, 7, v___x_816_);
lean_ctor_set(v___x_825_, 8, v___x_816_);
lean_ctor_set(v___x_825_, 9, v___x_819_);
lean_ctor_set(v___x_825_, 10, v_over_813_);
lean_ctor_set(v___x_825_, 11, v_keys_814_);
lean_ctor_set(v___x_825_, 12, v___x_816_);
lean_ctor_set(v___x_825_, 13, v___x_816_);
lean_ctor_set(v___x_825_, 14, v___x_816_);
lean_ctor_set(v___x_825_, 15, v___x_816_);
lean_ctor_set(v___x_825_, 16, v___x_816_);
lean_ctor_set(v___x_825_, 17, v___x_816_);
lean_ctor_set(v___x_825_, 18, v___x_816_);
lean_ctor_set(v___x_825_, 19, v___x_816_);
lean_ctor_set(v___x_825_, 20, v___x_816_);
lean_ctor_set(v___x_825_, 21, v___x_816_);
lean_ctor_set(v___x_825_, 22, v___x_816_);
lean_ctor_set(v___x_825_, 23, v___x_820_);
lean_ctor_set(v___x_825_, 24, v___x_816_);
lean_ctor_set(v___x_825_, 25, v___x_821_);
lean_ctor_set(v___x_825_, 26, v___x_822_);
lean_ctor_set(v___x_825_, 27, v_name_810_);
lean_ctor_set(v___x_825_, 28, v___x_823_);
lean_ctor_set(v___x_825_, 29, v___x_817_);
lean_ctor_set(v___x_825_, 30, v___x_816_);
lean_ctor_set(v___x_825_, 31, v___x_816_);
lean_ctor_set(v___x_825_, 32, v___x_816_);
lean_ctor_set(v___x_825_, 33, v___x_816_);
lean_ctor_set(v___x_825_, 34, v___x_824_);
lean_ctor_set(v___x_825_, 35, v___x_816_);
lean_ctor_set(v___x_825_, 36, v___x_816_);
lean_ctor_set_uint8(v___x_825_, sizeof(void*)*37, v___x_818_);
lean_ctor_set_uint8(v___x_825_, sizeof(void*)*37 + 1, v___x_818_);
lean_ctor_set_uint8(v___x_825_, sizeof(void*)*37 + 2, v___x_818_);
lean_ctor_set_uint8(v___x_825_, sizeof(void*)*37 + 3, v___x_818_);
lean_ctor_set_uint8(v___x_825_, sizeof(void*)*37 + 4, v___x_818_);
lean_ctor_set_uint8(v___x_825_, sizeof(void*)*37 + 5, v___x_818_);
lean_ctor_set_uint8(v___x_825_, sizeof(void*)*37 + 6, v___x_818_);
lean_ctor_set_uint8(v___x_825_, sizeof(void*)*37 + 7, v___x_818_);
lean_ctor_set_uint8(v___x_825_, sizeof(void*)*37 + 8, v___x_818_);
v___x_826_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_assumptions));
v___x_827_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__5));
v___x_828_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2));
v___x_829_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_829_, 0, v___x_826_);
lean_ctor_set(v___x_829_, 1, v___x_827_);
lean_ctor_set(v___x_829_, 2, v_factor_815_);
lean_ctor_set(v___x_829_, 3, v___x_828_);
lean_ctor_set(v___x_829_, 4, v___x_824_);
lean_ctor_set(v___x_829_, 5, v___x_816_);
v___x_830_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_830_, 0, v___x_825_);
lean_ctor_set(v___x_830_, 1, v_ins_811_);
lean_ctor_set(v___x_830_, 2, v___x_816_);
lean_ctor_set(v___x_830_, 3, v___x_829_);
lean_ctor_set(v___x_830_, 4, v___x_816_);
return v___x_830_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__0(void){
_start:
{
lean_object* v___x_831_; lean_object* v___x_832_; lean_object* v___x_833_; lean_object* v___x_834_; lean_object* v___x_835_; 
v___x_831_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_832_ = lean_box(0);
v___x_833_ = lean_unsigned_to_nat(0u);
v___x_834_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__0));
v___x_835_ = lp_TensorEngine_TensorEngine_Rules_Deep_linear(v___x_834_, v___x_833_, v___x_832_, v___x_831_, v___x_832_, v___x_832_);
return v___x_835_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__1(void){
_start:
{
lean_object* v___x_836_; lean_object* v___x_837_; lean_object* v___x_838_; lean_object* v___x_839_; lean_object* v___x_840_; lean_object* v___x_841_; uint8_t v___x_842_; lean_object* v___x_843_; lean_object* v___x_844_; lean_object* v___x_845_; lean_object* v___x_846_; lean_object* v___x_847_; 
v___x_836_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__4));
v___x_837_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__3));
v___x_838_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_839_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__1);
v___x_840_ = lean_unsigned_to_nat(0u);
v___x_841_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__2, &lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__2);
v___x_842_ = 0;
v___x_843_ = lean_box(0);
v___x_844_ = lean_box(0);
v___x_845_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_846_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__7));
v___x_847_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_847_, 0, v___x_846_);
lean_ctor_set(v___x_847_, 1, v___x_845_);
lean_ctor_set(v___x_847_, 2, v___x_844_);
lean_ctor_set(v___x_847_, 3, v___x_843_);
lean_ctor_set(v___x_847_, 4, v___x_843_);
lean_ctor_set(v___x_847_, 5, v___x_844_);
lean_ctor_set(v___x_847_, 6, v___x_844_);
lean_ctor_set(v___x_847_, 7, v___x_844_);
lean_ctor_set(v___x_847_, 8, v___x_844_);
lean_ctor_set(v___x_847_, 9, v___x_845_);
lean_ctor_set(v___x_847_, 10, v___x_844_);
lean_ctor_set(v___x_847_, 11, v___x_844_);
lean_ctor_set(v___x_847_, 12, v___x_844_);
lean_ctor_set(v___x_847_, 13, v___x_844_);
lean_ctor_set(v___x_847_, 14, v___x_844_);
lean_ctor_set(v___x_847_, 15, v___x_841_);
lean_ctor_set(v___x_847_, 16, v___x_844_);
lean_ctor_set(v___x_847_, 17, v___x_844_);
lean_ctor_set(v___x_847_, 18, v___x_844_);
lean_ctor_set(v___x_847_, 19, v___x_844_);
lean_ctor_set(v___x_847_, 20, v___x_844_);
lean_ctor_set(v___x_847_, 21, v___x_844_);
lean_ctor_set(v___x_847_, 22, v___x_844_);
lean_ctor_set(v___x_847_, 23, v___x_840_);
lean_ctor_set(v___x_847_, 24, v___x_844_);
lean_ctor_set(v___x_847_, 25, v___x_839_);
lean_ctor_set(v___x_847_, 26, v___x_838_);
lean_ctor_set(v___x_847_, 27, v___x_846_);
lean_ctor_set(v___x_847_, 28, v___x_837_);
lean_ctor_set(v___x_847_, 29, v___x_843_);
lean_ctor_set(v___x_847_, 30, v___x_844_);
lean_ctor_set(v___x_847_, 31, v___x_844_);
lean_ctor_set(v___x_847_, 32, v___x_844_);
lean_ctor_set(v___x_847_, 33, v___x_844_);
lean_ctor_set(v___x_847_, 34, v___x_836_);
lean_ctor_set(v___x_847_, 35, v___x_844_);
lean_ctor_set(v___x_847_, 36, v___x_844_);
lean_ctor_set_uint8(v___x_847_, sizeof(void*)*37, v___x_842_);
lean_ctor_set_uint8(v___x_847_, sizeof(void*)*37 + 1, v___x_842_);
lean_ctor_set_uint8(v___x_847_, sizeof(void*)*37 + 2, v___x_842_);
lean_ctor_set_uint8(v___x_847_, sizeof(void*)*37 + 3, v___x_842_);
lean_ctor_set_uint8(v___x_847_, sizeof(void*)*37 + 4, v___x_842_);
lean_ctor_set_uint8(v___x_847_, sizeof(void*)*37 + 5, v___x_842_);
lean_ctor_set_uint8(v___x_847_, sizeof(void*)*37 + 6, v___x_842_);
lean_ctor_set_uint8(v___x_847_, sizeof(void*)*37 + 7, v___x_842_);
lean_ctor_set_uint8(v___x_847_, sizeof(void*)*37 + 8, v___x_842_);
return v___x_847_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__4(void){
_start:
{
lean_object* v___x_857_; lean_object* v___x_858_; lean_object* v___x_859_; lean_object* v___x_860_; lean_object* v___x_861_; lean_object* v___x_862_; 
v___x_857_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_residual___closed__8));
v___x_858_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__3));
v___x_859_ = lean_box(0);
v___x_860_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__2));
v___x_861_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__1);
v___x_862_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_862_, 0, v___x_861_);
lean_ctor_set(v___x_862_, 1, v___x_860_);
lean_ctor_set(v___x_862_, 2, v___x_859_);
lean_ctor_set(v___x_862_, 3, v___x_858_);
lean_ctor_set(v___x_862_, 4, v___x_857_);
return v___x_862_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__5(void){
_start:
{
lean_object* v___x_863_; lean_object* v___x_864_; lean_object* v___x_865_; lean_object* v___x_866_; 
v___x_863_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_864_ = lean_unsigned_to_nat(2u);
v___x_865_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__0));
v___x_866_ = lp_TensorEngine_TensorEngine_Rules_Deep_norm(v___x_865_, v___x_864_, v___x_863_, v___x_863_);
return v___x_866_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6(void){
_start:
{
lean_object* v___x_867_; lean_object* v___x_868_; 
v___x_867_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__8);
v___x_868_ = lp_TensorEngine_TensorEngine_Rules_Deep_width(v___x_867_);
return v___x_868_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7(void){
_start:
{
lean_object* v___x_869_; lean_object* v___x_870_; 
v___x_869_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops___closed__6);
v___x_870_ = lp_TensorEngine_TensorEngine_Rules_Deep_width(v___x_869_);
return v___x_870_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__8(void){
_start:
{
lean_object* v___x_871_; lean_object* v___x_872_; lean_object* v___x_873_; lean_object* v___x_874_; lean_object* v___x_875_; lean_object* v___x_876_; 
v___x_871_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7);
v___x_872_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6);
v___x_873_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_874_ = lean_unsigned_to_nat(3u);
v___x_875_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__4));
v___x_876_ = lp_TensorEngine_TensorEngine_Rules_Deep_linear(v___x_875_, v___x_874_, v___x_873_, v___x_873_, v___x_872_, v___x_871_);
return v___x_876_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__9(void){
_start:
{
lean_object* v___x_877_; lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; 
v___x_877_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7);
v___x_878_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6);
v___x_879_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_880_ = lean_unsigned_to_nat(3u);
v___x_881_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__6));
v___x_882_ = lp_TensorEngine_TensorEngine_Rules_Deep_linear(v___x_881_, v___x_880_, v___x_879_, v___x_879_, v___x_878_, v___x_877_);
return v___x_882_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__10(void){
_start:
{
lean_object* v___x_883_; lean_object* v___x_884_; lean_object* v___x_885_; lean_object* v___x_886_; lean_object* v___x_887_; lean_object* v___x_888_; 
v___x_883_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7);
v___x_884_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6);
v___x_885_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_886_ = lean_unsigned_to_nat(3u);
v___x_887_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__8));
v___x_888_ = lp_TensorEngine_TensorEngine_Rules_Deep_linear(v___x_887_, v___x_886_, v___x_885_, v___x_885_, v___x_884_, v___x_883_);
return v___x_888_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__11(void){
_start:
{
lean_object* v___x_889_; lean_object* v___x_890_; lean_object* v___x_891_; lean_object* v___x_892_; 
v___x_889_ = lean_box(0);
v___x_890_ = lean_unsigned_to_nat(4u);
v___x_891_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__2));
v___x_892_ = lp_TensorEngine_TensorEngine_Rules_Deep_norm(v___x_891_, v___x_890_, v___x_889_, v___x_889_);
return v___x_892_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__12(void){
_start:
{
lean_object* v___x_893_; lean_object* v___x_894_; lean_object* v___x_895_; lean_object* v___x_896_; 
v___x_893_ = lean_box(0);
v___x_894_ = lean_unsigned_to_nat(5u);
v___x_895_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__4));
v___x_896_ = lp_TensorEngine_TensorEngine_Rules_Deep_norm(v___x_895_, v___x_894_, v___x_893_, v___x_893_);
return v___x_896_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__14(void){
_start:
{
lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; lean_object* v___x_904_; lean_object* v___x_905_; 
v___x_900_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2));
v___x_901_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_902_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__13));
v___x_903_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__11));
v___x_904_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__7));
v___x_905_ = lp_TensorEngine_TensorEngine_Rules_Deep_plain(v___x_904_, v___x_903_, v___x_902_, v___x_901_, v___x_900_, v___x_900_, v___x_900_);
return v___x_905_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__16(void){
_start:
{
lean_object* v___x_909_; lean_object* v___x_910_; lean_object* v___x_911_; lean_object* v___x_912_; lean_object* v___x_913_; lean_object* v___x_914_; lean_object* v___x_915_; 
v___x_909_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2));
v___x_910_ = lean_box(0);
v___x_911_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_912_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__15));
v___x_913_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__18));
v___x_914_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__17));
v___x_915_ = lp_TensorEngine_TensorEngine_Rules_Deep_plain(v___x_914_, v___x_913_, v___x_912_, v___x_911_, v___x_910_, v___x_909_, v___x_910_);
return v___x_915_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__18(void){
_start:
{
lean_object* v___x_919_; lean_object* v___x_920_; lean_object* v___x_921_; lean_object* v___x_922_; lean_object* v___x_923_; lean_object* v___x_924_; lean_object* v___x_925_; 
v___x_919_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__2));
v___x_920_ = lean_box(0);
v___x_921_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_922_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__17));
v___x_923_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__24));
v___x_924_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__23));
v___x_925_ = lp_TensorEngine_TensorEngine_Rules_Deep_plain(v___x_924_, v___x_923_, v___x_922_, v___x_921_, v___x_920_, v___x_919_, v___x_920_);
return v___x_925_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__20(void){
_start:
{
lean_object* v___x_929_; lean_object* v___x_930_; lean_object* v___x_931_; lean_object* v___x_932_; lean_object* v___x_933_; lean_object* v___x_934_; 
v___x_929_ = lean_box(0);
v___x_930_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_linear___closed__1));
v___x_931_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__19));
v___x_932_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__33));
v___x_933_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_ops___closed__32));
v___x_934_ = lp_TensorEngine_TensorEngine_Rules_Deep_plain(v___x_933_, v___x_932_, v___x_931_, v___x_930_, v___x_929_, v___x_929_, v___x_929_);
return v___x_934_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__21(void){
_start:
{
lean_object* v___x_935_; lean_object* v___x_936_; lean_object* v___x_937_; lean_object* v___x_938_; lean_object* v___x_939_; lean_object* v___x_940_; 
v___x_935_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7);
v___x_936_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6);
v___x_937_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_938_ = lean_unsigned_to_nat(12u);
v___x_939_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__10));
v___x_940_ = lp_TensorEngine_TensorEngine_Rules_Deep_linear(v___x_939_, v___x_938_, v___x_937_, v___x_937_, v___x_936_, v___x_935_);
return v___x_940_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__23(void){
_start:
{
lean_object* v___x_942_; lean_object* v___x_943_; lean_object* v___x_944_; lean_object* v___x_945_; 
v___x_942_ = lean_unsigned_to_nat(13u);
v___x_943_ = lean_unsigned_to_nat(2u);
v___x_944_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__22));
v___x_945_ = lp_TensorEngine_TensorEngine_Rules_Deep_residual(v___x_944_, v___x_943_, v___x_942_);
return v___x_945_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__24(void){
_start:
{
lean_object* v___x_946_; lean_object* v___x_947_; lean_object* v___x_948_; lean_object* v___x_949_; 
v___x_946_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_947_ = lean_unsigned_to_nat(14u);
v___x_948_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__6));
v___x_949_ = lp_TensorEngine_TensorEngine_Rules_Deep_norm(v___x_948_, v___x_947_, v___x_946_, v___x_946_);
return v___x_949_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__25(void){
_start:
{
lean_object* v___x_950_; lean_object* v___x_951_; lean_object* v___x_952_; lean_object* v___x_953_; lean_object* v___x_954_; lean_object* v___x_955_; 
v___x_950_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7);
v___x_951_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6);
v___x_952_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_953_ = lean_unsigned_to_nat(15u);
v___x_954_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__8));
v___x_955_ = lp_TensorEngine_TensorEngine_Rules_Deep_linear(v___x_954_, v___x_953_, v___x_952_, v___x_952_, v___x_951_, v___x_950_);
return v___x_955_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__28(void){
_start:
{
lean_object* v___x_960_; lean_object* v___x_961_; lean_object* v___x_962_; lean_object* v___x_963_; lean_object* v___x_964_; 
v___x_960_ = lean_box(0);
v___x_961_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__27));
v___x_962_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__26));
v___x_963_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Mlp2_relu___closed__0));
v___x_964_ = lp_TensorEngine_TensorEngine_Rules_Deep_plain(v___x_963_, v___x_963_, v___x_962_, v___x_961_, v___x_960_, v___x_960_, v___x_960_);
return v___x_964_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__29(void){
_start:
{
lean_object* v___x_965_; lean_object* v___x_966_; lean_object* v___x_967_; lean_object* v___x_968_; lean_object* v___x_969_; lean_object* v___x_970_; 
v___x_965_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7);
v___x_966_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__6);
v___x_967_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_968_ = lean_unsigned_to_nat(17u);
v___x_969_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_assumptions___closed__10));
v___x_970_ = lp_TensorEngine_TensorEngine_Rules_Deep_linear(v___x_969_, v___x_968_, v___x_967_, v___x_967_, v___x_966_, v___x_965_);
return v___x_970_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__31(void){
_start:
{
lean_object* v___x_972_; lean_object* v___x_973_; lean_object* v___x_974_; lean_object* v___x_975_; 
v___x_972_ = lean_unsigned_to_nat(18u);
v___x_973_ = lean_unsigned_to_nat(14u);
v___x_974_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__30));
v___x_975_ = lp_TensorEngine_TensorEngine_Rules_Deep_residual(v___x_974_, v___x_973_, v___x_972_);
return v___x_975_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__32(void){
_start:
{
lean_object* v___x_976_; lean_object* v___x_977_; lean_object* v___x_978_; lean_object* v___x_979_; 
v___x_976_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_977_ = lean_unsigned_to_nat(19u);
v___x_978_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__12));
v___x_979_ = lp_TensorEngine_TensorEngine_Rules_Deep_norm(v___x_978_, v___x_977_, v___x_976_, v___x_976_);
return v___x_979_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__33(void){
_start:
{
lean_object* v___x_980_; lean_object* v___x_981_; lean_object* v___x_982_; lean_object* v___x_983_; lean_object* v___x_984_; lean_object* v___x_985_; 
v___x_980_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__7);
v___x_981_ = lean_box(0);
v___x_982_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_norm___closed__0);
v___x_983_ = lean_unsigned_to_nat(20u);
v___x_984_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Attn_assumptions___closed__14));
v___x_985_ = lp_TensorEngine_TensorEngine_Rules_Deep_linear(v___x_984_, v___x_983_, v___x_982_, v___x_981_, v___x_980_, v___x_980_);
return v___x_985_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__34(void){
_start:
{
lean_object* v___x_986_; lean_object* v___x_987_; lean_object* v___x_988_; 
v___x_986_ = lean_box(0);
v___x_987_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__33, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__33);
v___x_988_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_988_, 0, v___x_987_);
lean_ctor_set(v___x_988_, 1, v___x_986_);
return v___x_988_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__35(void){
_start:
{
lean_object* v___x_989_; lean_object* v___x_990_; lean_object* v___x_991_; 
v___x_989_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__34, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__34);
v___x_990_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__32, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__32);
v___x_991_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_991_, 0, v___x_990_);
lean_ctor_set(v___x_991_, 1, v___x_989_);
return v___x_991_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__36(void){
_start:
{
lean_object* v___x_992_; lean_object* v___x_993_; lean_object* v___x_994_; 
v___x_992_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__35, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__35_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__35);
v___x_993_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__31, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__31);
v___x_994_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_994_, 0, v___x_993_);
lean_ctor_set(v___x_994_, 1, v___x_992_);
return v___x_994_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__37(void){
_start:
{
lean_object* v___x_995_; lean_object* v___x_996_; lean_object* v___x_997_; 
v___x_995_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__36, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__36_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__36);
v___x_996_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__29, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__29);
v___x_997_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_997_, 0, v___x_996_);
lean_ctor_set(v___x_997_, 1, v___x_995_);
return v___x_997_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__38(void){
_start:
{
lean_object* v___x_998_; lean_object* v___x_999_; lean_object* v___x_1000_; 
v___x_998_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__37, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__37_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__37);
v___x_999_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__28, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__28);
v___x_1000_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1000_, 0, v___x_999_);
lean_ctor_set(v___x_1000_, 1, v___x_998_);
return v___x_1000_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__39(void){
_start:
{
lean_object* v___x_1001_; lean_object* v___x_1002_; lean_object* v___x_1003_; 
v___x_1001_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__38, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__38_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__38);
v___x_1002_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__25, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__25);
v___x_1003_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1003_, 0, v___x_1002_);
lean_ctor_set(v___x_1003_, 1, v___x_1001_);
return v___x_1003_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__40(void){
_start:
{
lean_object* v___x_1004_; lean_object* v___x_1005_; lean_object* v___x_1006_; 
v___x_1004_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__39, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__39_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__39);
v___x_1005_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__24, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__24);
v___x_1006_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1006_, 0, v___x_1005_);
lean_ctor_set(v___x_1006_, 1, v___x_1004_);
return v___x_1006_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__41(void){
_start:
{
lean_object* v___x_1007_; lean_object* v___x_1008_; lean_object* v___x_1009_; 
v___x_1007_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__40, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__40);
v___x_1008_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__23, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__23);
v___x_1009_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1009_, 0, v___x_1008_);
lean_ctor_set(v___x_1009_, 1, v___x_1007_);
return v___x_1009_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__42(void){
_start:
{
lean_object* v___x_1010_; lean_object* v___x_1011_; lean_object* v___x_1012_; 
v___x_1010_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__41, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__41_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__41);
v___x_1011_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__21, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__21);
v___x_1012_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1012_, 0, v___x_1011_);
lean_ctor_set(v___x_1012_, 1, v___x_1010_);
return v___x_1012_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__43(void){
_start:
{
lean_object* v___x_1013_; lean_object* v___x_1014_; lean_object* v___x_1015_; 
v___x_1013_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__42, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__42_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__42);
v___x_1014_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__20, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__20);
v___x_1015_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1015_, 0, v___x_1014_);
lean_ctor_set(v___x_1015_, 1, v___x_1013_);
return v___x_1015_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__44(void){
_start:
{
lean_object* v___x_1016_; lean_object* v___x_1017_; lean_object* v___x_1018_; 
v___x_1016_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__43, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__43_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__43);
v___x_1017_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__18, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__18);
v___x_1018_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1018_, 0, v___x_1017_);
lean_ctor_set(v___x_1018_, 1, v___x_1016_);
return v___x_1018_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__45(void){
_start:
{
lean_object* v___x_1019_; lean_object* v___x_1020_; lean_object* v___x_1021_; 
v___x_1019_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__44, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__44_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__44);
v___x_1020_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__16, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__16);
v___x_1021_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1021_, 0, v___x_1020_);
lean_ctor_set(v___x_1021_, 1, v___x_1019_);
return v___x_1021_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__46(void){
_start:
{
lean_object* v___x_1022_; lean_object* v___x_1023_; lean_object* v___x_1024_; 
v___x_1022_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__45, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__45_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__45);
v___x_1023_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__14, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__14);
v___x_1024_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1024_, 0, v___x_1023_);
lean_ctor_set(v___x_1024_, 1, v___x_1022_);
return v___x_1024_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__47(void){
_start:
{
lean_object* v___x_1025_; lean_object* v___x_1026_; lean_object* v___x_1027_; 
v___x_1025_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__46, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__46_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__46);
v___x_1026_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__12, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__12);
v___x_1027_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1027_, 0, v___x_1026_);
lean_ctor_set(v___x_1027_, 1, v___x_1025_);
return v___x_1027_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__48(void){
_start:
{
lean_object* v___x_1028_; lean_object* v___x_1029_; lean_object* v___x_1030_; 
v___x_1028_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__47, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__47_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__47);
v___x_1029_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__11, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__11);
v___x_1030_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1030_, 0, v___x_1029_);
lean_ctor_set(v___x_1030_, 1, v___x_1028_);
return v___x_1030_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__49(void){
_start:
{
lean_object* v___x_1031_; lean_object* v___x_1032_; lean_object* v___x_1033_; 
v___x_1031_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__48, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__48_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__48);
v___x_1032_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__10);
v___x_1033_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1033_, 0, v___x_1032_);
lean_ctor_set(v___x_1033_, 1, v___x_1031_);
return v___x_1033_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__50(void){
_start:
{
lean_object* v___x_1034_; lean_object* v___x_1035_; lean_object* v___x_1036_; 
v___x_1034_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__49, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__49_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__49);
v___x_1035_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__9);
v___x_1036_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1036_, 0, v___x_1035_);
lean_ctor_set(v___x_1036_, 1, v___x_1034_);
return v___x_1036_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__51(void){
_start:
{
lean_object* v___x_1037_; lean_object* v___x_1038_; lean_object* v___x_1039_; 
v___x_1037_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__50, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__50_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__50);
v___x_1038_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__8);
v___x_1039_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1039_, 0, v___x_1038_);
lean_ctor_set(v___x_1039_, 1, v___x_1037_);
return v___x_1039_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__52(void){
_start:
{
lean_object* v___x_1040_; lean_object* v___x_1041_; lean_object* v___x_1042_; 
v___x_1040_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__51, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__51_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__51);
v___x_1041_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__5, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__5);
v___x_1042_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1042_, 0, v___x_1041_);
lean_ctor_set(v___x_1042_, 1, v___x_1040_);
return v___x_1042_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__53(void){
_start:
{
lean_object* v___x_1043_; lean_object* v___x_1044_; lean_object* v___x_1045_; 
v___x_1043_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__52, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__52_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__52);
v___x_1044_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__4, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__4);
v___x_1045_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1045_, 0, v___x_1044_);
lean_ctor_set(v___x_1045_, 1, v___x_1043_);
return v___x_1045_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__54(void){
_start:
{
lean_object* v___x_1046_; lean_object* v___x_1047_; lean_object* v___x_1048_; 
v___x_1046_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__53, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__53_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__53);
v___x_1047_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__0);
v___x_1048_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1048_, 0, v___x_1047_);
lean_ctor_set(v___x_1048_, 1, v___x_1046_);
return v___x_1048_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops(void){
_start:
{
lean_object* v___x_1049_; 
v___x_1049_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__54, &lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__54_once, _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops___closed__54);
return v___x_1049_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_ExamplesBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Graph(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_Examples(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_ExamplesBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Graph(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_Mlp2_ops = _init_lp_TensorEngine_TensorEngine_Rules_Mlp2_ops();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Mlp2_ops);
lp_TensorEngine_TensorEngine_Rules_Attn_ops = _init_lp_TensorEngine_TensorEngine_Rules_Attn_ops();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Attn_ops);
lp_TensorEngine_TensorEngine_Rules_Deep_ops = _init_lp_TensorEngine_TensorEngine_Rules_Deep_ops();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Deep_ops);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
