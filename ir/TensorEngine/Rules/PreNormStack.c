// Lean compiler output
// Module: TensorEngine.Rules.PreNormStack
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Graph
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
uint8_t lean_string_dec_eq(lean_object*, lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_width___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_width___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_width___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_width(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_depth___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_depth___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_depth___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "sign"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_e"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_a"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_b"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__6_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "W_out"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__7_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__13_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__16_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "res"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__18_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__19_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "linear"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "-"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "rms"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__3;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ln"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__10;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "act"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "relu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__13;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "residual"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__17;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__18_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "ln_f"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__20_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__21;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_ops(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_ops___boxed(lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_width(lean_object* v_q_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_3_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_width___closed__0));
v___x_4_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_4_, 0, v___x_3_);
lean_ctor_set(v___x_4_, 1, v_q_2_);
v___x_5_ = lean_box(0);
v___x_6_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_6_, 0, v___x_4_);
lean_ctor_set(v___x_6_, 1, v___x_5_);
return v___x_6_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(lean_object* v_q_8_){
_start:
{
lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v___x_9_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_depth___closed__0));
v___x_10_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_10_, 0, v___x_9_);
lean_ctor_set(v___x_10_, 1, v_q_8_);
v___x_11_ = lean_box(0);
v___x_12_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_12_, 0, v___x_10_);
lean_ctor_set(v___x_12_, 1, v___x_11_);
return v___x_12_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions(lean_object* v_coherence_54_){
_start:
{
lean_object* v___x_55_; lean_object* v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___y_64_; uint8_t v___x_67_; 
v___x_55_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__0));
v___x_56_ = lean_box(0);
v___x_57_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__12));
v___x_58_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__13));
v___x_59_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__14));
v___x_60_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__15));
v___x_61_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__16));
v___x_62_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__17));
v___x_67_ = lean_string_dec_eq(v_coherence_54_, v___x_60_);
if (v___x_67_ == 0)
{
v___y_64_ = v___x_56_;
goto v___jp_63_;
}
else
{
lean_object* v___x_68_; 
v___x_68_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__19));
v___y_64_ = v___x_68_;
goto v___jp_63_;
}
v___jp_63_:
{
lean_object* v___x_65_; lean_object* v___x_66_; 
v___x_65_ = lean_box(0);
lean_inc(v___y_64_);
v___x_66_ = lean_alloc_ctor(0, 12, 0);
lean_ctor_set(v___x_66_, 0, v___x_55_);
lean_ctor_set(v___x_66_, 1, v___x_57_);
lean_ctor_set(v___x_66_, 2, v___x_59_);
lean_ctor_set(v___x_66_, 3, v___x_60_);
lean_ctor_set(v___x_66_, 4, v___x_61_);
lean_ctor_set(v___x_66_, 5, v___x_62_);
lean_ctor_set(v___x_66_, 6, v___x_56_);
lean_ctor_set(v___x_66_, 7, v___x_56_);
lean_ctor_set(v___x_66_, 8, v___x_58_);
lean_ctor_set(v___x_66_, 9, v___y_64_);
lean_ctor_set(v___x_66_, 10, v___x_65_);
lean_ctor_set(v___x_66_, 11, v___x_56_);
return v___x_66_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___boxed(lean_object* v_coherence_69_){
_start:
{
lean_object* v_res_70_; 
v_res_70_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions(v_coherence_69_);
lean_dec_ref(v_coherence_69_);
return v_res_70_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear(lean_object* v_pda_78_, lean_object* v_name_79_, lean_object* v_i_80_, lean_object* v_fi_81_, lean_object* v_fo_82_, lean_object* v_sigma_83_, lean_object* v_mu_84_){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; uint8_t v___x_88_; lean_object* v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; 
v___x_85_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__0));
v___x_86_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__1));
lean_inc_ref(v_name_79_);
v___x_87_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_87_, 0, v_name_79_);
v___x_88_ = 0;
v___x_89_ = lean_box(0);
v___x_90_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__2));
v___x_91_ = lean_box(0);
v___x_92_ = lean_unsigned_to_nat(0u);
lean_inc(v_fi_81_);
v___x_93_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_93_, 0, v_fi_81_);
lean_ctor_set(v___x_93_, 1, v___x_89_);
v___x_94_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__3));
v___x_95_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__4));
lean_inc(v_fo_82_);
v___x_96_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_96_, 0, v___x_85_);
lean_ctor_set(v___x_96_, 1, v___x_86_);
lean_ctor_set(v___x_96_, 2, v___x_87_);
lean_ctor_set(v___x_96_, 3, v_fi_81_);
lean_ctor_set(v___x_96_, 4, v_fo_82_);
lean_ctor_set(v___x_96_, 5, v___x_90_);
lean_ctor_set(v___x_96_, 6, v___x_91_);
lean_ctor_set(v___x_96_, 7, v___x_91_);
lean_ctor_set(v___x_96_, 8, v___x_91_);
lean_ctor_set(v___x_96_, 9, v___x_86_);
lean_ctor_set(v___x_96_, 10, v___x_91_);
lean_ctor_set(v___x_96_, 11, v___x_91_);
lean_ctor_set(v___x_96_, 12, v___x_91_);
lean_ctor_set(v___x_96_, 13, v___x_91_);
lean_ctor_set(v___x_96_, 14, v___x_91_);
lean_ctor_set(v___x_96_, 15, v___x_91_);
lean_ctor_set(v___x_96_, 16, v___x_91_);
lean_ctor_set(v___x_96_, 17, v___x_91_);
lean_ctor_set(v___x_96_, 18, v___x_91_);
lean_ctor_set(v___x_96_, 19, v___x_91_);
lean_ctor_set(v___x_96_, 20, v___x_91_);
lean_ctor_set(v___x_96_, 21, v___x_91_);
lean_ctor_set(v___x_96_, 22, v___x_91_);
lean_ctor_set(v___x_96_, 23, v___x_92_);
lean_ctor_set(v___x_96_, 24, v___x_91_);
lean_ctor_set(v___x_96_, 25, v___x_93_);
lean_ctor_set(v___x_96_, 26, v_fo_82_);
lean_ctor_set(v___x_96_, 27, v_name_79_);
lean_ctor_set(v___x_96_, 28, v___x_94_);
lean_ctor_set(v___x_96_, 29, v___x_89_);
lean_ctor_set(v___x_96_, 30, v___x_91_);
lean_ctor_set(v___x_96_, 31, v___x_91_);
lean_ctor_set(v___x_96_, 32, v___x_91_);
lean_ctor_set(v___x_96_, 33, v___x_91_);
lean_ctor_set(v___x_96_, 34, v___x_95_);
lean_ctor_set(v___x_96_, 35, v___x_91_);
lean_ctor_set(v___x_96_, 36, v___x_91_);
lean_ctor_set_uint8(v___x_96_, sizeof(void*)*37, v___x_88_);
lean_ctor_set_uint8(v___x_96_, sizeof(void*)*37 + 1, v___x_88_);
lean_ctor_set_uint8(v___x_96_, sizeof(void*)*37 + 2, v___x_88_);
lean_ctor_set_uint8(v___x_96_, sizeof(void*)*37 + 3, v___x_88_);
lean_ctor_set_uint8(v___x_96_, sizeof(void*)*37 + 4, v___x_88_);
lean_ctor_set_uint8(v___x_96_, sizeof(void*)*37 + 5, v___x_88_);
lean_ctor_set_uint8(v___x_96_, sizeof(void*)*37 + 6, v___x_88_);
lean_ctor_set_uint8(v___x_96_, sizeof(void*)*37 + 7, v___x_88_);
lean_ctor_set_uint8(v___x_96_, sizeof(void*)*37 + 8, v___x_88_);
v___x_97_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_97_, 0, v_i_80_);
lean_ctor_set(v___x_97_, 1, v___x_89_);
v___x_98_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_98_, 0, v_sigma_83_);
v___x_99_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_99_, 0, v_mu_84_);
lean_inc_ref(v___x_99_);
v___x_100_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_100_, 0, v___x_98_);
lean_ctor_set(v___x_100_, 1, v___x_99_);
lean_ctor_set(v___x_100_, 2, v___x_99_);
v___x_101_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_101_, 0, v___x_100_);
v___x_102_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions(v_pda_78_);
v___x_103_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__5));
v___x_104_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_104_, 0, v___x_102_);
lean_ctor_set(v___x_104_, 1, v___x_103_);
lean_ctor_set(v___x_104_, 2, v___x_90_);
lean_ctor_set(v___x_104_, 3, v___x_90_);
lean_ctor_set(v___x_104_, 4, v___x_95_);
lean_ctor_set(v___x_104_, 5, v___x_91_);
v___x_105_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_105_, 0, v___x_96_);
lean_ctor_set(v___x_105_, 1, v___x_97_);
lean_ctor_set(v___x_105_, 2, v___x_101_);
lean_ctor_set(v___x_105_, 3, v___x_104_);
lean_ctor_set(v___x_105_, 4, v___x_91_);
return v___x_105_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___boxed(lean_object* v_pda_106_, lean_object* v_name_107_, lean_object* v_i_108_, lean_object* v_fi_109_, lean_object* v_fo_110_, lean_object* v_sigma_111_, lean_object* v_mu_112_){
_start:
{
lean_object* v_res_113_; 
v_res_113_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_linear(v_pda_106_, v_name_107_, v_i_108_, v_fi_109_, v_fo_110_, v_sigma_111_, v_mu_112_);
lean_dec_ref(v_pda_106_);
return v_res_113_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2(void){
_start:
{
lean_object* v___x_116_; lean_object* v___x_117_; 
v___x_116_ = lean_unsigned_to_nat(1u);
v___x_117_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_116_);
return v___x_117_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3(void){
_start:
{
lean_object* v___x_118_; lean_object* v___x_119_; 
v___x_118_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2);
v___x_119_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_width(v___x_118_);
return v___x_119_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__4(void){
_start:
{
lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_120_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3);
v___x_121_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_121_, 0, v___x_120_);
return v___x_121_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5(void){
_start:
{
lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; 
v___x_122_ = lean_box(0);
v___x_123_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3);
v___x_124_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_124_, 0, v___x_123_);
lean_ctor_set(v___x_124_, 1, v___x_122_);
return v___x_124_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm(lean_object* v_pda_125_, lean_object* v_name_126_, lean_object* v_i_127_){
_start:
{
lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; uint8_t v___x_132_; lean_object* v___x_133_; lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; 
v___x_128_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__0));
v___x_129_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__1));
v___x_130_ = lean_box(0);
v___x_131_ = lean_box(0);
v___x_132_ = 0;
v___x_133_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__1));
v___x_134_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3);
v___x_135_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__4, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__4);
v___x_136_ = lean_unsigned_to_nat(0u);
v___x_137_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5);
v___x_138_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__3));
v___x_139_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__4));
v___x_140_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_140_, 0, v___x_128_);
lean_ctor_set(v___x_140_, 1, v___x_129_);
lean_ctor_set(v___x_140_, 2, v___x_130_);
lean_ctor_set(v___x_140_, 3, v___x_131_);
lean_ctor_set(v___x_140_, 4, v___x_131_);
lean_ctor_set(v___x_140_, 5, v___x_130_);
lean_ctor_set(v___x_140_, 6, v___x_130_);
lean_ctor_set(v___x_140_, 7, v___x_130_);
lean_ctor_set(v___x_140_, 8, v___x_130_);
lean_ctor_set(v___x_140_, 9, v___x_133_);
lean_ctor_set(v___x_140_, 10, v___x_135_);
lean_ctor_set(v___x_140_, 11, v___x_130_);
lean_ctor_set(v___x_140_, 12, v___x_130_);
lean_ctor_set(v___x_140_, 13, v___x_130_);
lean_ctor_set(v___x_140_, 14, v___x_130_);
lean_ctor_set(v___x_140_, 15, v___x_130_);
lean_ctor_set(v___x_140_, 16, v___x_130_);
lean_ctor_set(v___x_140_, 17, v___x_130_);
lean_ctor_set(v___x_140_, 18, v___x_130_);
lean_ctor_set(v___x_140_, 19, v___x_130_);
lean_ctor_set(v___x_140_, 20, v___x_130_);
lean_ctor_set(v___x_140_, 21, v___x_130_);
lean_ctor_set(v___x_140_, 22, v___x_130_);
lean_ctor_set(v___x_140_, 23, v___x_136_);
lean_ctor_set(v___x_140_, 24, v___x_130_);
lean_ctor_set(v___x_140_, 25, v___x_137_);
lean_ctor_set(v___x_140_, 26, v___x_134_);
lean_ctor_set(v___x_140_, 27, v_name_126_);
lean_ctor_set(v___x_140_, 28, v___x_138_);
lean_ctor_set(v___x_140_, 29, v___x_131_);
lean_ctor_set(v___x_140_, 30, v___x_130_);
lean_ctor_set(v___x_140_, 31, v___x_130_);
lean_ctor_set(v___x_140_, 32, v___x_130_);
lean_ctor_set(v___x_140_, 33, v___x_130_);
lean_ctor_set(v___x_140_, 34, v___x_139_);
lean_ctor_set(v___x_140_, 35, v___x_130_);
lean_ctor_set(v___x_140_, 36, v___x_130_);
lean_ctor_set_uint8(v___x_140_, sizeof(void*)*37, v___x_132_);
lean_ctor_set_uint8(v___x_140_, sizeof(void*)*37 + 1, v___x_132_);
lean_ctor_set_uint8(v___x_140_, sizeof(void*)*37 + 2, v___x_132_);
lean_ctor_set_uint8(v___x_140_, sizeof(void*)*37 + 3, v___x_132_);
lean_ctor_set_uint8(v___x_140_, sizeof(void*)*37 + 4, v___x_132_);
lean_ctor_set_uint8(v___x_140_, sizeof(void*)*37 + 5, v___x_132_);
lean_ctor_set_uint8(v___x_140_, sizeof(void*)*37 + 6, v___x_132_);
lean_ctor_set_uint8(v___x_140_, sizeof(void*)*37 + 7, v___x_132_);
lean_ctor_set_uint8(v___x_140_, sizeof(void*)*37 + 8, v___x_132_);
v___x_141_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_141_, 0, v_i_127_);
lean_ctor_set(v___x_141_, 1, v___x_131_);
v___x_142_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions(v_pda_125_);
v___x_143_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__5));
v___x_144_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__2));
v___x_145_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_145_, 0, v___x_142_);
lean_ctor_set(v___x_145_, 1, v___x_143_);
lean_ctor_set(v___x_145_, 2, v___x_130_);
lean_ctor_set(v___x_145_, 3, v___x_144_);
lean_ctor_set(v___x_145_, 4, v___x_139_);
lean_ctor_set(v___x_145_, 5, v___x_130_);
v___x_146_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_146_, 0, v___x_140_);
lean_ctor_set(v___x_146_, 1, v___x_141_);
lean_ctor_set(v___x_146_, 2, v___x_130_);
lean_ctor_set(v___x_146_, 3, v___x_145_);
lean_ctor_set(v___x_146_, 4, v___x_130_);
return v___x_146_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___boxed(lean_object* v_pda_147_, lean_object* v_name_148_, lean_object* v_i_149_){
_start:
{
lean_object* v_res_150_; 
v_res_150_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_norm(v_pda_147_, v_name_148_, v_i_149_);
lean_dec_ref(v_pda_147_);
return v_res_150_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__1(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; 
v___x_152_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2);
v___x_153_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(v___x_152_);
return v___x_153_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__2(void){
_start:
{
lean_object* v___x_154_; lean_object* v___x_155_; 
v___x_154_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__1, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__1);
v___x_155_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_155_, 0, v___x_154_);
return v___x_155_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__3(void){
_start:
{
lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; uint8_t v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v___x_167_; 
v___x_156_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__4));
v___x_157_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__3));
v___x_158_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3);
v___x_159_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5);
v___x_160_ = lean_unsigned_to_nat(0u);
v___x_161_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__2, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__2);
v___x_162_ = 0;
v___x_163_ = lean_box(0);
v___x_164_ = lean_box(0);
v___x_165_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__1));
v___x_166_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__0));
v___x_167_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_167_, 0, v___x_166_);
lean_ctor_set(v___x_167_, 1, v___x_165_);
lean_ctor_set(v___x_167_, 2, v___x_164_);
lean_ctor_set(v___x_167_, 3, v___x_163_);
lean_ctor_set(v___x_167_, 4, v___x_163_);
lean_ctor_set(v___x_167_, 5, v___x_164_);
lean_ctor_set(v___x_167_, 6, v___x_164_);
lean_ctor_set(v___x_167_, 7, v___x_164_);
lean_ctor_set(v___x_167_, 8, v___x_164_);
lean_ctor_set(v___x_167_, 9, v___x_165_);
lean_ctor_set(v___x_167_, 10, v___x_164_);
lean_ctor_set(v___x_167_, 11, v___x_164_);
lean_ctor_set(v___x_167_, 12, v___x_164_);
lean_ctor_set(v___x_167_, 13, v___x_164_);
lean_ctor_set(v___x_167_, 14, v___x_164_);
lean_ctor_set(v___x_167_, 15, v___x_161_);
lean_ctor_set(v___x_167_, 16, v___x_164_);
lean_ctor_set(v___x_167_, 17, v___x_164_);
lean_ctor_set(v___x_167_, 18, v___x_164_);
lean_ctor_set(v___x_167_, 19, v___x_164_);
lean_ctor_set(v___x_167_, 20, v___x_164_);
lean_ctor_set(v___x_167_, 21, v___x_164_);
lean_ctor_set(v___x_167_, 22, v___x_164_);
lean_ctor_set(v___x_167_, 23, v___x_160_);
lean_ctor_set(v___x_167_, 24, v___x_164_);
lean_ctor_set(v___x_167_, 25, v___x_159_);
lean_ctor_set(v___x_167_, 26, v___x_158_);
lean_ctor_set(v___x_167_, 27, v___x_166_);
lean_ctor_set(v___x_167_, 28, v___x_157_);
lean_ctor_set(v___x_167_, 29, v___x_163_);
lean_ctor_set(v___x_167_, 30, v___x_164_);
lean_ctor_set(v___x_167_, 31, v___x_164_);
lean_ctor_set(v___x_167_, 32, v___x_164_);
lean_ctor_set(v___x_167_, 33, v___x_164_);
lean_ctor_set(v___x_167_, 34, v___x_156_);
lean_ctor_set(v___x_167_, 35, v___x_164_);
lean_ctor_set(v___x_167_, 36, v___x_164_);
lean_ctor_set_uint8(v___x_167_, sizeof(void*)*37, v___x_162_);
lean_ctor_set_uint8(v___x_167_, sizeof(void*)*37 + 1, v___x_162_);
lean_ctor_set_uint8(v___x_167_, sizeof(void*)*37 + 2, v___x_162_);
lean_ctor_set_uint8(v___x_167_, sizeof(void*)*37 + 3, v___x_162_);
lean_ctor_set_uint8(v___x_167_, sizeof(void*)*37 + 4, v___x_162_);
lean_ctor_set_uint8(v___x_167_, sizeof(void*)*37 + 5, v___x_162_);
lean_ctor_set_uint8(v___x_167_, sizeof(void*)*37 + 6, v___x_162_);
lean_ctor_set_uint8(v___x_167_, sizeof(void*)*37 + 7, v___x_162_);
lean_ctor_set_uint8(v___x_167_, sizeof(void*)*37 + 8, v___x_162_);
return v___x_167_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7(void){
_start:
{
lean_object* v___x_174_; lean_object* v___x_175_; 
v___x_174_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__2);
v___x_175_ = l_Rat_neg(v___x_174_);
return v___x_175_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__8(void){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; 
v___x_176_ = lean_unsigned_to_nat(2u);
v___x_177_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_176_);
return v___x_177_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9(void){
_start:
{
lean_object* v___x_178_; lean_object* v___x_179_; lean_object* v___x_180_; 
v___x_178_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__8, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__8);
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7);
v___x_180_ = l_Rat_div(v___x_179_, v___x_178_);
return v___x_180_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__10(void){
_start:
{
lean_object* v___x_181_; lean_object* v___x_182_; 
v___x_181_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9);
v___x_182_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_width(v___x_181_);
return v___x_182_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__13(void){
_start:
{
lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; uint8_t v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; 
v___x_185_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__4));
v___x_186_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__3));
v___x_187_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3);
v___x_188_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5);
v___x_189_ = lean_unsigned_to_nat(0u);
v___x_190_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__1));
v___x_191_ = 0;
v___x_192_ = lean_box(0);
v___x_193_ = lean_box(0);
v___x_194_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__12));
v___x_195_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__11));
v___x_196_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_196_, 0, v___x_195_);
lean_ctor_set(v___x_196_, 1, v___x_194_);
lean_ctor_set(v___x_196_, 2, v___x_193_);
lean_ctor_set(v___x_196_, 3, v___x_192_);
lean_ctor_set(v___x_196_, 4, v___x_192_);
lean_ctor_set(v___x_196_, 5, v___x_193_);
lean_ctor_set(v___x_196_, 6, v___x_193_);
lean_ctor_set(v___x_196_, 7, v___x_193_);
lean_ctor_set(v___x_196_, 8, v___x_193_);
lean_ctor_set(v___x_196_, 9, v___x_190_);
lean_ctor_set(v___x_196_, 10, v___x_193_);
lean_ctor_set(v___x_196_, 11, v___x_193_);
lean_ctor_set(v___x_196_, 12, v___x_193_);
lean_ctor_set(v___x_196_, 13, v___x_193_);
lean_ctor_set(v___x_196_, 14, v___x_193_);
lean_ctor_set(v___x_196_, 15, v___x_193_);
lean_ctor_set(v___x_196_, 16, v___x_193_);
lean_ctor_set(v___x_196_, 17, v___x_193_);
lean_ctor_set(v___x_196_, 18, v___x_193_);
lean_ctor_set(v___x_196_, 19, v___x_193_);
lean_ctor_set(v___x_196_, 20, v___x_193_);
lean_ctor_set(v___x_196_, 21, v___x_193_);
lean_ctor_set(v___x_196_, 22, v___x_193_);
lean_ctor_set(v___x_196_, 23, v___x_189_);
lean_ctor_set(v___x_196_, 24, v___x_193_);
lean_ctor_set(v___x_196_, 25, v___x_188_);
lean_ctor_set(v___x_196_, 26, v___x_187_);
lean_ctor_set(v___x_196_, 27, v___x_195_);
lean_ctor_set(v___x_196_, 28, v___x_186_);
lean_ctor_set(v___x_196_, 29, v___x_192_);
lean_ctor_set(v___x_196_, 30, v___x_193_);
lean_ctor_set(v___x_196_, 31, v___x_193_);
lean_ctor_set(v___x_196_, 32, v___x_193_);
lean_ctor_set(v___x_196_, 33, v___x_193_);
lean_ctor_set(v___x_196_, 34, v___x_185_);
lean_ctor_set(v___x_196_, 35, v___x_193_);
lean_ctor_set(v___x_196_, 36, v___x_193_);
lean_ctor_set_uint8(v___x_196_, sizeof(void*)*37, v___x_191_);
lean_ctor_set_uint8(v___x_196_, sizeof(void*)*37 + 1, v___x_191_);
lean_ctor_set_uint8(v___x_196_, sizeof(void*)*37 + 2, v___x_191_);
lean_ctor_set_uint8(v___x_196_, sizeof(void*)*37 + 3, v___x_191_);
lean_ctor_set_uint8(v___x_196_, sizeof(void*)*37 + 4, v___x_191_);
lean_ctor_set_uint8(v___x_196_, sizeof(void*)*37 + 5, v___x_191_);
lean_ctor_set_uint8(v___x_196_, sizeof(void*)*37 + 6, v___x_191_);
lean_ctor_set_uint8(v___x_196_, sizeof(void*)*37 + 7, v___x_191_);
lean_ctor_set_uint8(v___x_196_, sizeof(void*)*37 + 8, v___x_191_);
return v___x_196_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__16(void){
_start:
{
lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___x_203_; 
v___x_201_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__5);
v___x_202_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3);
v___x_203_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_203_, 0, v___x_202_);
lean_ctor_set(v___x_203_, 1, v___x_201_);
return v___x_203_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__17(void){
_start:
{
lean_object* v___x_204_; lean_object* v___x_205_; lean_object* v___x_206_; lean_object* v___x_207_; lean_object* v___x_208_; lean_object* v___x_209_; lean_object* v___x_210_; uint8_t v___x_211_; lean_object* v___x_212_; lean_object* v___x_213_; lean_object* v___x_214_; lean_object* v___x_215_; lean_object* v___x_216_; 
v___x_204_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__4));
v___x_205_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__3));
v___x_206_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__18));
v___x_207_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3);
v___x_208_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__16, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__16);
v___x_209_ = lean_unsigned_to_nat(0u);
v___x_210_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__2, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__2);
v___x_211_ = 0;
v___x_212_ = lean_box(0);
v___x_213_ = lean_box(0);
v___x_214_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__1));
v___x_215_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__15));
v___x_216_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_216_, 0, v___x_215_);
lean_ctor_set(v___x_216_, 1, v___x_214_);
lean_ctor_set(v___x_216_, 2, v___x_213_);
lean_ctor_set(v___x_216_, 3, v___x_212_);
lean_ctor_set(v___x_216_, 4, v___x_212_);
lean_ctor_set(v___x_216_, 5, v___x_213_);
lean_ctor_set(v___x_216_, 6, v___x_213_);
lean_ctor_set(v___x_216_, 7, v___x_213_);
lean_ctor_set(v___x_216_, 8, v___x_213_);
lean_ctor_set(v___x_216_, 9, v___x_214_);
lean_ctor_set(v___x_216_, 10, v___x_213_);
lean_ctor_set(v___x_216_, 11, v___x_213_);
lean_ctor_set(v___x_216_, 12, v___x_213_);
lean_ctor_set(v___x_216_, 13, v___x_213_);
lean_ctor_set(v___x_216_, 14, v___x_213_);
lean_ctor_set(v___x_216_, 15, v___x_210_);
lean_ctor_set(v___x_216_, 16, v___x_213_);
lean_ctor_set(v___x_216_, 17, v___x_213_);
lean_ctor_set(v___x_216_, 18, v___x_213_);
lean_ctor_set(v___x_216_, 19, v___x_213_);
lean_ctor_set(v___x_216_, 20, v___x_213_);
lean_ctor_set(v___x_216_, 21, v___x_213_);
lean_ctor_set(v___x_216_, 22, v___x_213_);
lean_ctor_set(v___x_216_, 23, v___x_209_);
lean_ctor_set(v___x_216_, 24, v___x_213_);
lean_ctor_set(v___x_216_, 25, v___x_208_);
lean_ctor_set(v___x_216_, 26, v___x_207_);
lean_ctor_set(v___x_216_, 27, v___x_206_);
lean_ctor_set(v___x_216_, 28, v___x_205_);
lean_ctor_set(v___x_216_, 29, v___x_212_);
lean_ctor_set(v___x_216_, 30, v___x_213_);
lean_ctor_set(v___x_216_, 31, v___x_213_);
lean_ctor_set(v___x_216_, 32, v___x_213_);
lean_ctor_set(v___x_216_, 33, v___x_213_);
lean_ctor_set(v___x_216_, 34, v___x_204_);
lean_ctor_set(v___x_216_, 35, v___x_213_);
lean_ctor_set(v___x_216_, 36, v___x_213_);
lean_ctor_set_uint8(v___x_216_, sizeof(void*)*37, v___x_211_);
lean_ctor_set_uint8(v___x_216_, sizeof(void*)*37 + 1, v___x_211_);
lean_ctor_set_uint8(v___x_216_, sizeof(void*)*37 + 2, v___x_211_);
lean_ctor_set_uint8(v___x_216_, sizeof(void*)*37 + 3, v___x_211_);
lean_ctor_set_uint8(v___x_216_, sizeof(void*)*37 + 4, v___x_211_);
lean_ctor_set_uint8(v___x_216_, sizeof(void*)*37 + 5, v___x_211_);
lean_ctor_set_uint8(v___x_216_, sizeof(void*)*37 + 6, v___x_211_);
lean_ctor_set_uint8(v___x_216_, sizeof(void*)*37 + 7, v___x_211_);
lean_ctor_set_uint8(v___x_216_, sizeof(void*)*37 + 8, v___x_211_);
return v___x_216_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__21(void){
_start:
{
lean_object* v___x_224_; lean_object* v___x_225_; 
v___x_224_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7);
v___x_225_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_width(v___x_224_);
return v___x_225_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith(lean_object* v_pda_226_, lean_object* v_k_227_, lean_object* v_mu_228_){
_start:
{
lean_object* v___x_229_; lean_object* v___x_230_; lean_object* v___x_231_; lean_object* v___x_232_; lean_object* v___x_233_; lean_object* v___x_234_; lean_object* v___x_235_; lean_object* v___x_236_; lean_object* v___x_237_; lean_object* v___x_238_; lean_object* v___x_239_; lean_object* v___x_240_; lean_object* v___x_241_; lean_object* v___x_242_; lean_object* v___x_243_; lean_object* v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; lean_object* v___x_247_; lean_object* v___x_248_; lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; lean_object* v___x_255_; lean_object* v___x_256_; lean_object* v___x_257_; lean_object* v___x_258_; lean_object* v___x_259_; lean_object* v___x_260_; lean_object* v___x_261_; lean_object* v___x_262_; lean_object* v___x_263_; lean_object* v___x_264_; lean_object* v___x_265_; lean_object* v___x_266_; lean_object* v___x_267_; lean_object* v___x_268_; lean_object* v___x_269_; lean_object* v___x_270_; lean_object* v___x_271_; lean_object* v___x_272_; lean_object* v___x_273_; lean_object* v___x_274_; lean_object* v___x_275_; lean_object* v___x_276_; lean_object* v___x_277_; lean_object* v___x_278_; 
v___x_229_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__1));
v___x_230_ = lean_unsigned_to_nat(0u);
v___x_231_ = lean_box(0);
v___x_232_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_norm___closed__3);
v___x_233_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_linear(v_pda_226_, v___x_229_, v___x_230_, v___x_231_, v___x_232_, v___x_231_, v___x_231_);
v___x_234_ = lean_box(0);
v___x_235_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__4));
v___x_236_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__3);
v___x_237_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__4));
v___x_238_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions(v_pda_226_);
v___x_239_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__5));
v___x_240_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_linear___closed__2));
lean_inc_ref(v___x_238_);
v___x_241_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_241_, 0, v___x_238_);
lean_ctor_set(v___x_241_, 1, v___x_239_);
lean_ctor_set(v___x_241_, 2, v___x_234_);
lean_ctor_set(v___x_241_, 3, v___x_240_);
lean_ctor_set(v___x_241_, 4, v___x_235_);
lean_ctor_set(v___x_241_, 5, v___x_234_);
v___x_242_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__5));
lean_inc_ref(v___x_241_);
v___x_243_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_243_, 0, v___x_236_);
lean_ctor_set(v___x_243_, 1, v___x_237_);
lean_ctor_set(v___x_243_, 2, v___x_234_);
lean_ctor_set(v___x_243_, 3, v___x_241_);
lean_ctor_set(v___x_243_, 4, v___x_242_);
v___x_244_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__6));
v___x_245_ = lean_unsigned_to_nat(2u);
v___x_246_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_norm(v_pda_226_, v___x_244_, v___x_245_);
v___x_247_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__3));
v___x_248_ = lean_unsigned_to_nat(3u);
v___x_249_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__10, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__10);
lean_inc(v_mu_228_);
v___x_250_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_linear(v_pda_226_, v___x_247_, v___x_248_, v___x_232_, v___x_232_, v___x_249_, v_mu_228_);
v___x_251_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__13, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__13);
v___x_252_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__14));
v___x_253_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_253_, 0, v___x_251_);
lean_ctor_set(v___x_253_, 1, v___x_252_);
lean_ctor_set(v___x_253_, 2, v___x_234_);
lean_ctor_set(v___x_253_, 3, v___x_241_);
lean_ctor_set(v___x_253_, 4, v___x_234_);
v___x_254_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__5));
v___x_255_ = lean_unsigned_to_nat(5u);
v___x_256_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_linear(v_pda_226_, v___x_254_, v___x_255_, v___x_232_, v___x_232_, v___x_249_, v_mu_228_);
v___x_257_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__17, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__17);
v___x_258_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__19));
v___x_259_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_depth(v_k_227_);
v___x_260_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_260_, 0, v___x_259_);
v___x_261_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_261_, 0, v___x_238_);
lean_ctor_set(v___x_261_, 1, v___x_239_);
lean_ctor_set(v___x_261_, 2, v___x_260_);
lean_ctor_set(v___x_261_, 3, v___x_240_);
lean_ctor_set(v___x_261_, 4, v___x_235_);
lean_ctor_set(v___x_261_, 5, v___x_234_);
v___x_262_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_262_, 0, v___x_257_);
lean_ctor_set(v___x_262_, 1, v___x_258_);
lean_ctor_set(v___x_262_, 2, v___x_234_);
lean_ctor_set(v___x_262_, 3, v___x_261_);
lean_ctor_set(v___x_262_, 4, v___x_242_);
v___x_263_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__20));
v___x_264_ = lean_unsigned_to_nat(7u);
v___x_265_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_norm(v_pda_226_, v___x_263_, v___x_264_);
v___x_266_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_assumptions___closed__7));
v___x_267_ = lean_unsigned_to_nat(8u);
v___x_268_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__21, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__21);
v___x_269_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_linear(v_pda_226_, v___x_266_, v___x_267_, v___x_232_, v___x_231_, v___x_268_, v___x_268_);
v___x_270_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_270_, 0, v___x_269_);
lean_ctor_set(v___x_270_, 1, v___x_231_);
v___x_271_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_271_, 0, v___x_265_);
lean_ctor_set(v___x_271_, 1, v___x_270_);
v___x_272_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_272_, 0, v___x_262_);
lean_ctor_set(v___x_272_, 1, v___x_271_);
v___x_273_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_273_, 0, v___x_256_);
lean_ctor_set(v___x_273_, 1, v___x_272_);
v___x_274_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_274_, 0, v___x_253_);
lean_ctor_set(v___x_274_, 1, v___x_273_);
v___x_275_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_275_, 0, v___x_250_);
lean_ctor_set(v___x_275_, 1, v___x_274_);
v___x_276_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_276_, 0, v___x_246_);
lean_ctor_set(v___x_276_, 1, v___x_275_);
v___x_277_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_277_, 0, v___x_243_);
lean_ctor_set(v___x_277_, 1, v___x_276_);
v___x_278_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_278_, 0, v___x_233_);
lean_ctor_set(v___x_278_, 1, v___x_277_);
return v___x_278_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___boxed(lean_object* v_pda_279_, lean_object* v_k_280_, lean_object* v_mu_281_){
_start:
{
lean_object* v_res_282_; 
v_res_282_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith(v_pda_279_, v_k_280_, v_mu_281_);
lean_dec_ref(v_pda_279_);
return v_res_282_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_ops(lean_object* v_pda_283_){
_start:
{
lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v___x_286_; 
v___x_284_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7);
v___x_285_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__21, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__21);
v___x_286_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith(v_pda_283_, v___x_284_, v___x_285_);
return v___x_286_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_ops___boxed(lean_object* v_pda_287_){
_start:
{
lean_object* v_res_288_; 
v_res_288_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_ops(v_pda_287_);
lean_dec_ref(v_pda_287_);
return v_res_288_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__0(void){
_start:
{
lean_object* v___x_289_; lean_object* v___x_290_; lean_object* v___x_291_; 
v___x_289_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9);
v___x_290_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_depth___closed__0));
v___x_291_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_291_, 0, v___x_290_);
lean_ctor_set(v___x_291_, 1, v___x_289_);
return v___x_291_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__1(void){
_start:
{
lean_object* v___x_292_; lean_object* v___x_293_; lean_object* v___x_294_; 
v___x_292_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__7);
v___x_293_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_PreNorm_width___closed__0));
v___x_294_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_294_, 0, v___x_293_);
lean_ctor_set(v___x_294_, 1, v___x_292_);
return v___x_294_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__2(void){
_start:
{
lean_object* v___x_295_; lean_object* v___x_296_; lean_object* v___x_297_; 
v___x_295_ = lean_box(0);
v___x_296_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__1, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__1);
v___x_297_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_297_, 0, v___x_296_);
lean_ctor_set(v___x_297_, 1, v___x_295_);
return v___x_297_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__3(void){
_start:
{
lean_object* v___x_298_; lean_object* v___x_299_; lean_object* v___x_300_; 
v___x_298_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__2, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__2);
v___x_299_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__0, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__0);
v___x_300_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_300_, 0, v___x_299_);
lean_ctor_set(v___x_300_, 1, v___x_298_);
return v___x_300_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf(lean_object* v_pda_301_){
_start:
{
lean_object* v___x_302_; lean_object* v___x_303_; lean_object* v___x_304_; 
v___x_302_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith___closed__9);
v___x_303_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__3, &lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___closed__3);
v___x_304_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_opsWith(v_pda_301_, v___x_302_, v___x_303_);
return v___x_304_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf___boxed(lean_object* v_pda_305_){
_start:
{
lean_object* v_res_306_; 
v_res_306_ = lp_TensorEngine_TensorEngine_Rules_PreNorm_opsHalf(v_pda_305_);
lean_dec_ref(v_pda_305_);
return v_res_306_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Graph(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_PreNormStack(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Graph(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
