// Lean compiler output
// Module: TensorEngine.Rules.ExamplesMore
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
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* l_List_reverse___redArg(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_width___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "width"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_width___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_width___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_width(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_depth___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "depth"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_depth___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_depth___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_depth(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_positions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "positions"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_positions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_positions___closed__0_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_positions(lean_object*);
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "aligned"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "training"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__4_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_assume(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "linear"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "-"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_linear(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "bias"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_bias(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "rms"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0;
static lean_once_cell_t lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1;
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_plain(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stream"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_stream(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "W_in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "flat"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "b_in"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "sign"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "W_h1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "b_h1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "W_out"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__1_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "b_out"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__13_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__13_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__15_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__16_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__17_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__17_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__18_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__19_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__19_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_ranks(lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_ranks___boxed(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "act"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "h0"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__1_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "relu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "h1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__9_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops___closed__0;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__0;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "embed"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_q"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_k"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__4_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_v"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__6_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "q_norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__8_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "k_norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_o"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__12_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "step_attn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__14_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__15_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "W_up"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__16_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__16_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "W_down"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__18_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__18_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__19_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "step_mlp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__20_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "unembed"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__22_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__22_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "logit_scale"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__24_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__24_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__25_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__25_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__23_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__26_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__21_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__27_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__19_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__28_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__29_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__17_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__29_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__30_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__15_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__30_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__31_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__13_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__31_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__32_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__11_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__32_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__33_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__9_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__33_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__34_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__34_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__35_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__36_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__36_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__37_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__38_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__39_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__39;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__2;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "residual"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__6;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__0_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__7_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__0;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "embed_norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__3;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__8;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "contract"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "scores"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(8) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(7) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__13;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "softmax"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__14_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "probs"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__15_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(9) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__16_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__17;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "attend"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "attn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__20_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(10) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__20_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__21_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__22;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "reshape"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__23_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "merge"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__24_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(11) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__25_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__26;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__27;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "res_attn_norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__28_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__29;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "res_attn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__30_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__32;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(16) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__33_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "gelu"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__34_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__35;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__36_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__36;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "res_mlp_norm"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__37_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__38;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "res_mlp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__39_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__40;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__41;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "gain"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__42 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__42_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__24_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__43_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__44 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__44_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*37 + 16, .m_other = 37, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__42_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__43_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__44_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__24_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__45_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(21) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__46 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__46_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__47;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__48_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__48;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__52;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__53_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__53;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__54;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__55;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__56;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__57;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__58;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__59;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__60;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__61_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__61;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__62;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__63_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__63;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__64_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__64;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__65_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__65;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__66_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__66;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__67_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__67;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__68_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__68;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__69_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__69;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__70_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__70;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__71_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__71;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_ops;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_e"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__1_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__2;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_a"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__3_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__4;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__6;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__13;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "nb"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__14_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__15;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_b"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__16 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__16_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__17;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__18;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__22;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "res"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__23 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__23_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__24;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__25_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__25_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__27_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__28;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__29;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__30;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__31;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__32;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__34;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__35_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__35;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__36_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__36;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_1"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__0_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__0_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_2"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__2_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__10_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__5_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__3_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__5_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__1_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__6_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__7_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__10;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "concat"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "cat"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__12_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__13_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__13;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__14_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__16;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__17_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__17;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ln"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__18_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__23;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__24_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__24;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__25;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_CatNorm_ops;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_width(lean_object* v_q_2_){
_start:
{
lean_object* v___x_3_; lean_object* v___x_4_; lean_object* v___x_5_; lean_object* v___x_6_; 
v___x_3_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_width___closed__0));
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_depth(lean_object* v_q_8_){
_start:
{
lean_object* v___x_9_; lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v___x_9_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_depth___closed__0));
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
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_positions(lean_object* v_q_14_){
_start:
{
lean_object* v___x_15_; lean_object* v___x_16_; lean_object* v___x_17_; lean_object* v___x_18_; 
v___x_15_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_positions___closed__0));
v___x_16_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_16_, 0, v___x_15_);
lean_ctor_set(v___x_16_, 1, v_q_14_);
v___x_17_ = lean_box(0);
v___x_18_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_18_, 0, v___x_16_);
lean_ctor_set(v___x_18_, 1, v___x_17_);
return v___x_18_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_assume(lean_object* v_ua_27_, lean_object* v_st_28_, lean_object* v_ranks_29_){
_start:
{
lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; lean_object* v___x_34_; lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; 
v___x_30_ = lean_box(0);
v___x_31_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__0));
v___x_32_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__1));
v___x_33_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__2));
v___x_34_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__3));
v___x_35_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__4));
v___x_36_ = lean_box(0);
v___x_37_ = lean_alloc_ctor(0, 12, 0);
lean_ctor_set(v___x_37_, 0, v_ua_27_);
lean_ctor_set(v___x_37_, 1, v_st_28_);
lean_ctor_set(v___x_37_, 2, v___x_32_);
lean_ctor_set(v___x_37_, 3, v___x_33_);
lean_ctor_set(v___x_37_, 4, v___x_34_);
lean_ctor_set(v___x_37_, 5, v___x_35_);
lean_ctor_set(v___x_37_, 6, v_ranks_29_);
lean_ctor_set(v___x_37_, 7, v___x_30_);
lean_ctor_set(v___x_37_, 8, v___x_31_);
lean_ctor_set(v___x_37_, 9, v___x_30_);
lean_ctor_set(v___x_37_, 10, v___x_36_);
lean_ctor_set(v___x_37_, 11, v___x_30_);
return v___x_37_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_linear(lean_object* v_a_45_, lean_object* v_name_46_, lean_object* v_i_47_, lean_object* v_fi_48_, lean_object* v_fo_49_, lean_object* v_sigma_50_, lean_object* v_mu_51_, lean_object* v_exact_52_){
_start:
{
lean_object* v___x_53_; lean_object* v___x_54_; lean_object* v___x_55_; uint8_t v___x_56_; lean_object* v___x_57_; lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; lean_object* v___x_64_; lean_object* v___x_65_; lean_object* v___x_66_; lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; 
v___x_53_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__0));
v___x_54_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
lean_inc_ref(v_name_46_);
v___x_55_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_55_, 0, v_name_46_);
v___x_56_ = 0;
v___x_57_ = lean_box(0);
v___x_58_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2));
v___x_59_ = lean_box(0);
v___x_60_ = lean_unsigned_to_nat(0u);
lean_inc(v_fi_48_);
v___x_61_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_61_, 0, v_fi_48_);
lean_ctor_set(v___x_61_, 1, v___x_57_);
v___x_62_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3));
v___x_63_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
lean_inc(v_fo_49_);
v___x_64_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_64_, 0, v___x_53_);
lean_ctor_set(v___x_64_, 1, v___x_54_);
lean_ctor_set(v___x_64_, 2, v___x_55_);
lean_ctor_set(v___x_64_, 3, v_fi_48_);
lean_ctor_set(v___x_64_, 4, v_fo_49_);
lean_ctor_set(v___x_64_, 5, v___x_58_);
lean_ctor_set(v___x_64_, 6, v___x_59_);
lean_ctor_set(v___x_64_, 7, v___x_59_);
lean_ctor_set(v___x_64_, 8, v___x_59_);
lean_ctor_set(v___x_64_, 9, v___x_54_);
lean_ctor_set(v___x_64_, 10, v___x_59_);
lean_ctor_set(v___x_64_, 11, v___x_59_);
lean_ctor_set(v___x_64_, 12, v___x_59_);
lean_ctor_set(v___x_64_, 13, v___x_59_);
lean_ctor_set(v___x_64_, 14, v___x_59_);
lean_ctor_set(v___x_64_, 15, v___x_59_);
lean_ctor_set(v___x_64_, 16, v___x_59_);
lean_ctor_set(v___x_64_, 17, v___x_59_);
lean_ctor_set(v___x_64_, 18, v___x_59_);
lean_ctor_set(v___x_64_, 19, v___x_59_);
lean_ctor_set(v___x_64_, 20, v___x_59_);
lean_ctor_set(v___x_64_, 21, v___x_59_);
lean_ctor_set(v___x_64_, 22, v___x_59_);
lean_ctor_set(v___x_64_, 23, v___x_60_);
lean_ctor_set(v___x_64_, 24, v___x_59_);
lean_ctor_set(v___x_64_, 25, v___x_61_);
lean_ctor_set(v___x_64_, 26, v_fo_49_);
lean_ctor_set(v___x_64_, 27, v_name_46_);
lean_ctor_set(v___x_64_, 28, v___x_62_);
lean_ctor_set(v___x_64_, 29, v___x_57_);
lean_ctor_set(v___x_64_, 30, v___x_59_);
lean_ctor_set(v___x_64_, 31, v___x_59_);
lean_ctor_set(v___x_64_, 32, v___x_59_);
lean_ctor_set(v___x_64_, 33, v___x_59_);
lean_ctor_set(v___x_64_, 34, v___x_63_);
lean_ctor_set(v___x_64_, 35, v___x_59_);
lean_ctor_set(v___x_64_, 36, v___x_59_);
lean_ctor_set_uint8(v___x_64_, sizeof(void*)*37, v___x_56_);
lean_ctor_set_uint8(v___x_64_, sizeof(void*)*37 + 1, v___x_56_);
lean_ctor_set_uint8(v___x_64_, sizeof(void*)*37 + 2, v___x_56_);
lean_ctor_set_uint8(v___x_64_, sizeof(void*)*37 + 3, v___x_56_);
lean_ctor_set_uint8(v___x_64_, sizeof(void*)*37 + 4, v___x_56_);
lean_ctor_set_uint8(v___x_64_, sizeof(void*)*37 + 5, v___x_56_);
lean_ctor_set_uint8(v___x_64_, sizeof(void*)*37 + 6, v___x_56_);
lean_ctor_set_uint8(v___x_64_, sizeof(void*)*37 + 7, v___x_56_);
lean_ctor_set_uint8(v___x_64_, sizeof(void*)*37 + 8, v___x_56_);
v___x_65_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_65_, 0, v_i_47_);
lean_ctor_set(v___x_65_, 1, v___x_57_);
v___x_66_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_66_, 0, v_sigma_50_);
v___x_67_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_67_, 0, v_mu_51_);
lean_inc_ref(v___x_67_);
v___x_68_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_68_, 0, v___x_66_);
lean_ctor_set(v___x_68_, 1, v___x_67_);
lean_ctor_set(v___x_68_, 2, v___x_67_);
v___x_69_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_69_, 0, v___x_68_);
v___x_70_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v___x_71_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_71_, 0, v_exact_52_);
v___x_72_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_72_, 0, v_a_45_);
lean_ctor_set(v___x_72_, 1, v___x_70_);
lean_ctor_set(v___x_72_, 2, v___x_58_);
lean_ctor_set(v___x_72_, 3, v___x_71_);
lean_ctor_set(v___x_72_, 4, v___x_63_);
lean_ctor_set(v___x_72_, 5, v___x_59_);
v___x_73_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_73_, 0, v___x_64_);
lean_ctor_set(v___x_73_, 1, v___x_65_);
lean_ctor_set(v___x_73_, 2, v___x_69_);
lean_ctor_set(v___x_73_, 3, v___x_72_);
lean_ctor_set(v___x_73_, 4, v___x_59_);
return v___x_73_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_bias(lean_object* v_a_80_, lean_object* v_name_81_, lean_object* v_i_82_, lean_object* v_n_83_, lean_object* v_exact_84_){
_start:
{
lean_object* v___x_85_; lean_object* v___x_86_; lean_object* v___x_87_; lean_object* v___x_88_; uint8_t v___x_89_; lean_object* v___x_90_; lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___x_85_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__0));
v___x_86_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
lean_inc_ref(v_name_81_);
v___x_87_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_87_, 0, v_name_81_);
v___x_88_ = lean_box(0);
v___x_89_ = 0;
v___x_90_ = lean_box(0);
v___x_91_ = lean_unsigned_to_nat(0u);
lean_inc_n(v_n_83_, 2);
v___x_92_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_92_, 0, v_n_83_);
lean_ctor_set(v___x_92_, 1, v___x_88_);
v___x_93_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3));
v___x_94_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_95_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_95_, 0, v___x_85_);
lean_ctor_set(v___x_95_, 1, v___x_86_);
lean_ctor_set(v___x_95_, 2, v___x_87_);
lean_ctor_set(v___x_95_, 3, v___x_88_);
lean_ctor_set(v___x_95_, 4, v_n_83_);
lean_ctor_set(v___x_95_, 5, v___x_90_);
lean_ctor_set(v___x_95_, 6, v___x_90_);
lean_ctor_set(v___x_95_, 7, v___x_90_);
lean_ctor_set(v___x_95_, 8, v___x_90_);
lean_ctor_set(v___x_95_, 9, v___x_86_);
lean_ctor_set(v___x_95_, 10, v___x_90_);
lean_ctor_set(v___x_95_, 11, v___x_90_);
lean_ctor_set(v___x_95_, 12, v___x_90_);
lean_ctor_set(v___x_95_, 13, v___x_90_);
lean_ctor_set(v___x_95_, 14, v___x_90_);
lean_ctor_set(v___x_95_, 15, v___x_90_);
lean_ctor_set(v___x_95_, 16, v___x_90_);
lean_ctor_set(v___x_95_, 17, v___x_90_);
lean_ctor_set(v___x_95_, 18, v___x_90_);
lean_ctor_set(v___x_95_, 19, v___x_90_);
lean_ctor_set(v___x_95_, 20, v___x_90_);
lean_ctor_set(v___x_95_, 21, v___x_90_);
lean_ctor_set(v___x_95_, 22, v___x_90_);
lean_ctor_set(v___x_95_, 23, v___x_91_);
lean_ctor_set(v___x_95_, 24, v___x_90_);
lean_ctor_set(v___x_95_, 25, v___x_92_);
lean_ctor_set(v___x_95_, 26, v_n_83_);
lean_ctor_set(v___x_95_, 27, v_name_81_);
lean_ctor_set(v___x_95_, 28, v___x_93_);
lean_ctor_set(v___x_95_, 29, v___x_88_);
lean_ctor_set(v___x_95_, 30, v___x_90_);
lean_ctor_set(v___x_95_, 31, v___x_90_);
lean_ctor_set(v___x_95_, 32, v___x_90_);
lean_ctor_set(v___x_95_, 33, v___x_90_);
lean_ctor_set(v___x_95_, 34, v___x_94_);
lean_ctor_set(v___x_95_, 35, v___x_90_);
lean_ctor_set(v___x_95_, 36, v___x_90_);
lean_ctor_set_uint8(v___x_95_, sizeof(void*)*37, v___x_89_);
lean_ctor_set_uint8(v___x_95_, sizeof(void*)*37 + 1, v___x_89_);
lean_ctor_set_uint8(v___x_95_, sizeof(void*)*37 + 2, v___x_89_);
lean_ctor_set_uint8(v___x_95_, sizeof(void*)*37 + 3, v___x_89_);
lean_ctor_set_uint8(v___x_95_, sizeof(void*)*37 + 4, v___x_89_);
lean_ctor_set_uint8(v___x_95_, sizeof(void*)*37 + 5, v___x_89_);
lean_ctor_set_uint8(v___x_95_, sizeof(void*)*37 + 6, v___x_89_);
lean_ctor_set_uint8(v___x_95_, sizeof(void*)*37 + 7, v___x_89_);
lean_ctor_set_uint8(v___x_95_, sizeof(void*)*37 + 8, v___x_89_);
v___x_96_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_96_, 0, v_i_82_);
lean_ctor_set(v___x_96_, 1, v___x_88_);
v___x_97_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_bias___closed__2));
v___x_98_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v___x_99_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_99_, 0, v_exact_84_);
v___x_100_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_100_, 0, v_a_80_);
lean_ctor_set(v___x_100_, 1, v___x_98_);
lean_ctor_set(v___x_100_, 2, v___x_90_);
lean_ctor_set(v___x_100_, 3, v___x_99_);
lean_ctor_set(v___x_100_, 4, v___x_94_);
lean_ctor_set(v___x_100_, 5, v___x_90_);
v___x_101_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_101_, 0, v___x_95_);
lean_ctor_set(v___x_101_, 1, v___x_96_);
lean_ctor_set(v___x_101_, 2, v___x_97_);
lean_ctor_set(v___x_101_, 3, v___x_100_);
lean_ctor_set(v___x_101_, 4, v___x_90_);
return v___x_101_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain(lean_object* v_a_104_, lean_object* v_name_105_, lean_object* v_i_106_, lean_object* v_n_107_, lean_object* v_exact_108_){
_start:
{
lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; uint8_t v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; lean_object* v___x_123_; lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_109_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__0));
v___x_110_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_111_ = lean_box(0);
v___x_112_ = lean_box(0);
v___x_113_ = 0;
v___x_114_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__1));
lean_inc_n(v_n_107_, 2);
v___x_115_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_115_, 0, v_n_107_);
v___x_116_ = lean_unsigned_to_nat(0u);
v___x_117_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_117_, 0, v_n_107_);
lean_ctor_set(v___x_117_, 1, v___x_112_);
v___x_118_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3));
v___x_119_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_120_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_120_, 0, v___x_109_);
lean_ctor_set(v___x_120_, 1, v___x_110_);
lean_ctor_set(v___x_120_, 2, v___x_111_);
lean_ctor_set(v___x_120_, 3, v___x_112_);
lean_ctor_set(v___x_120_, 4, v___x_112_);
lean_ctor_set(v___x_120_, 5, v___x_111_);
lean_ctor_set(v___x_120_, 6, v___x_111_);
lean_ctor_set(v___x_120_, 7, v___x_111_);
lean_ctor_set(v___x_120_, 8, v___x_111_);
lean_ctor_set(v___x_120_, 9, v___x_114_);
lean_ctor_set(v___x_120_, 10, v___x_115_);
lean_ctor_set(v___x_120_, 11, v___x_111_);
lean_ctor_set(v___x_120_, 12, v___x_111_);
lean_ctor_set(v___x_120_, 13, v___x_111_);
lean_ctor_set(v___x_120_, 14, v___x_111_);
lean_ctor_set(v___x_120_, 15, v___x_111_);
lean_ctor_set(v___x_120_, 16, v___x_111_);
lean_ctor_set(v___x_120_, 17, v___x_111_);
lean_ctor_set(v___x_120_, 18, v___x_111_);
lean_ctor_set(v___x_120_, 19, v___x_111_);
lean_ctor_set(v___x_120_, 20, v___x_111_);
lean_ctor_set(v___x_120_, 21, v___x_111_);
lean_ctor_set(v___x_120_, 22, v___x_111_);
lean_ctor_set(v___x_120_, 23, v___x_116_);
lean_ctor_set(v___x_120_, 24, v___x_111_);
lean_ctor_set(v___x_120_, 25, v___x_117_);
lean_ctor_set(v___x_120_, 26, v_n_107_);
lean_ctor_set(v___x_120_, 27, v_name_105_);
lean_ctor_set(v___x_120_, 28, v___x_118_);
lean_ctor_set(v___x_120_, 29, v___x_112_);
lean_ctor_set(v___x_120_, 30, v___x_111_);
lean_ctor_set(v___x_120_, 31, v___x_111_);
lean_ctor_set(v___x_120_, 32, v___x_111_);
lean_ctor_set(v___x_120_, 33, v___x_111_);
lean_ctor_set(v___x_120_, 34, v___x_119_);
lean_ctor_set(v___x_120_, 35, v___x_111_);
lean_ctor_set(v___x_120_, 36, v___x_111_);
lean_ctor_set_uint8(v___x_120_, sizeof(void*)*37, v___x_113_);
lean_ctor_set_uint8(v___x_120_, sizeof(void*)*37 + 1, v___x_113_);
lean_ctor_set_uint8(v___x_120_, sizeof(void*)*37 + 2, v___x_113_);
lean_ctor_set_uint8(v___x_120_, sizeof(void*)*37 + 3, v___x_113_);
lean_ctor_set_uint8(v___x_120_, sizeof(void*)*37 + 4, v___x_113_);
lean_ctor_set_uint8(v___x_120_, sizeof(void*)*37 + 5, v___x_113_);
lean_ctor_set_uint8(v___x_120_, sizeof(void*)*37 + 6, v___x_113_);
lean_ctor_set_uint8(v___x_120_, sizeof(void*)*37 + 7, v___x_113_);
lean_ctor_set_uint8(v___x_120_, sizeof(void*)*37 + 8, v___x_113_);
v___x_121_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_121_, 0, v_i_106_);
lean_ctor_set(v___x_121_, 1, v___x_112_);
v___x_122_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v___x_123_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_123_, 0, v_exact_108_);
v___x_124_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_124_, 0, v_a_104_);
lean_ctor_set(v___x_124_, 1, v___x_122_);
lean_ctor_set(v___x_124_, 2, v___x_111_);
lean_ctor_set(v___x_124_, 3, v___x_123_);
lean_ctor_set(v___x_124_, 4, v___x_119_);
lean_ctor_set(v___x_124_, 5, v___x_111_);
v___x_125_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_125_, 0, v___x_120_);
lean_ctor_set(v___x_125_, 1, v___x_121_);
lean_ctor_set(v___x_125_, 2, v___x_111_);
lean_ctor_set(v___x_125_, 3, v___x_124_);
lean_ctor_set(v___x_125_, 4, v___x_111_);
return v___x_125_;
}
}
static lean_object* _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0(void){
_start:
{
lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_126_ = lean_unsigned_to_nat(1u);
v___x_127_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_126_);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1(void){
_start:
{
lean_object* v___x_128_; lean_object* v___x_129_; 
v___x_128_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0);
v___x_129_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v___x_128_);
return v___x_129_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0(lean_object* v_a_130_, lean_object* v_a_131_){
_start:
{
if (lean_obj_tag(v_a_130_) == 0)
{
lean_object* v___x_132_; 
v___x_132_ = l_List_reverse___redArg(v_a_131_);
return v___x_132_;
}
else
{
lean_object* v_tail_133_; lean_object* v___x_135_; uint8_t v_isShared_136_; uint8_t v_isSharedCheck_142_; 
v_tail_133_ = lean_ctor_get(v_a_130_, 1);
v_isSharedCheck_142_ = !lean_is_exclusive(v_a_130_);
if (v_isSharedCheck_142_ == 0)
{
lean_object* v_unused_143_; 
v_unused_143_ = lean_ctor_get(v_a_130_, 0);
lean_dec(v_unused_143_);
v___x_135_ = v_a_130_;
v_isShared_136_ = v_isSharedCheck_142_;
goto v_resetjp_134_;
}
else
{
lean_inc(v_tail_133_);
lean_dec(v_a_130_);
v___x_135_ = lean_box(0);
v_isShared_136_ = v_isSharedCheck_142_;
goto v_resetjp_134_;
}
v_resetjp_134_:
{
lean_object* v___x_137_; lean_object* v___x_139_; 
v___x_137_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
if (v_isShared_136_ == 0)
{
lean_ctor_set(v___x_135_, 1, v_a_131_);
lean_ctor_set(v___x_135_, 0, v___x_137_);
v___x_139_ = v___x_135_;
goto v_reusejp_138_;
}
else
{
lean_object* v_reuseFailAlloc_141_; 
v_reuseFailAlloc_141_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v_reuseFailAlloc_141_, 0, v___x_137_);
lean_ctor_set(v_reuseFailAlloc_141_, 1, v_a_131_);
v___x_139_ = v_reuseFailAlloc_141_;
goto v_reusejp_138_;
}
v_reusejp_138_:
{
v_a_130_ = v_tail_133_;
v_a_131_ = v___x_139_;
goto _start;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_plain(lean_object* v_a_144_, lean_object* v_kind_145_, lean_object* v_name_146_, lean_object* v_ins_147_, lean_object* v_fn_148_, lean_object* v_over_149_, lean_object* v_keys_150_, lean_object* v_factor_151_){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; uint8_t v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; 
v___x_152_ = lean_box(0);
v___x_153_ = lean_box(0);
v___x_154_ = 0;
v___x_155_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_156_ = lean_unsigned_to_nat(0u);
lean_inc(v_ins_147_);
v___x_157_ = lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0(v_ins_147_, v___x_153_);
v___x_158_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_159_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3));
v___x_160_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_161_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_161_, 0, v_kind_145_);
lean_ctor_set(v___x_161_, 1, v_fn_148_);
lean_ctor_set(v___x_161_, 2, v___x_152_);
lean_ctor_set(v___x_161_, 3, v___x_153_);
lean_ctor_set(v___x_161_, 4, v___x_153_);
lean_ctor_set(v___x_161_, 5, v___x_152_);
lean_ctor_set(v___x_161_, 6, v___x_152_);
lean_ctor_set(v___x_161_, 7, v___x_152_);
lean_ctor_set(v___x_161_, 8, v___x_152_);
lean_ctor_set(v___x_161_, 9, v___x_155_);
lean_ctor_set(v___x_161_, 10, v_over_149_);
lean_ctor_set(v___x_161_, 11, v_keys_150_);
lean_ctor_set(v___x_161_, 12, v___x_152_);
lean_ctor_set(v___x_161_, 13, v___x_152_);
lean_ctor_set(v___x_161_, 14, v___x_152_);
lean_ctor_set(v___x_161_, 15, v___x_152_);
lean_ctor_set(v___x_161_, 16, v___x_152_);
lean_ctor_set(v___x_161_, 17, v___x_152_);
lean_ctor_set(v___x_161_, 18, v___x_152_);
lean_ctor_set(v___x_161_, 19, v___x_152_);
lean_ctor_set(v___x_161_, 20, v___x_152_);
lean_ctor_set(v___x_161_, 21, v___x_152_);
lean_ctor_set(v___x_161_, 22, v___x_152_);
lean_ctor_set(v___x_161_, 23, v___x_156_);
lean_ctor_set(v___x_161_, 24, v___x_152_);
lean_ctor_set(v___x_161_, 25, v___x_157_);
lean_ctor_set(v___x_161_, 26, v___x_158_);
lean_ctor_set(v___x_161_, 27, v_name_146_);
lean_ctor_set(v___x_161_, 28, v___x_159_);
lean_ctor_set(v___x_161_, 29, v___x_153_);
lean_ctor_set(v___x_161_, 30, v___x_152_);
lean_ctor_set(v___x_161_, 31, v___x_152_);
lean_ctor_set(v___x_161_, 32, v___x_152_);
lean_ctor_set(v___x_161_, 33, v___x_152_);
lean_ctor_set(v___x_161_, 34, v___x_160_);
lean_ctor_set(v___x_161_, 35, v___x_152_);
lean_ctor_set(v___x_161_, 36, v___x_152_);
lean_ctor_set_uint8(v___x_161_, sizeof(void*)*37, v___x_154_);
lean_ctor_set_uint8(v___x_161_, sizeof(void*)*37 + 1, v___x_154_);
lean_ctor_set_uint8(v___x_161_, sizeof(void*)*37 + 2, v___x_154_);
lean_ctor_set_uint8(v___x_161_, sizeof(void*)*37 + 3, v___x_154_);
lean_ctor_set_uint8(v___x_161_, sizeof(void*)*37 + 4, v___x_154_);
lean_ctor_set_uint8(v___x_161_, sizeof(void*)*37 + 5, v___x_154_);
lean_ctor_set_uint8(v___x_161_, sizeof(void*)*37 + 6, v___x_154_);
lean_ctor_set_uint8(v___x_161_, sizeof(void*)*37 + 7, v___x_154_);
lean_ctor_set_uint8(v___x_161_, sizeof(void*)*37 + 8, v___x_154_);
v___x_162_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v___x_163_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2));
v___x_164_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_164_, 0, v_a_144_);
lean_ctor_set(v___x_164_, 1, v___x_162_);
lean_ctor_set(v___x_164_, 2, v_factor_151_);
lean_ctor_set(v___x_164_, 3, v___x_163_);
lean_ctor_set(v___x_164_, 4, v___x_160_);
lean_ctor_set(v___x_164_, 5, v___x_152_);
v___x_165_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_165_, 0, v___x_161_);
lean_ctor_set(v___x_165_, 1, v_ins_147_);
lean_ctor_set(v___x_165_, 2, v___x_152_);
lean_ctor_set(v___x_165_, 3, v___x_164_);
lean_ctor_set(v___x_165_, 4, v___x_152_);
return v___x_165_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__1(void){
_start:
{
lean_object* v___x_167_; lean_object* v___x_168_; 
v___x_167_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0);
v___x_168_ = lp_TensorEngine_TensorEngine_Rules_Ex_depth(v___x_167_);
return v___x_168_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2(void){
_start:
{
lean_object* v___x_169_; lean_object* v___x_170_; 
v___x_169_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__1, &lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__1);
v___x_170_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_170_, 0, v___x_169_);
return v___x_170_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3(void){
_start:
{
lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___x_173_; 
v___x_171_ = lean_box(0);
v___x_172_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_173_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_173_, 0, v___x_172_);
lean_ctor_set(v___x_173_, 1, v___x_171_);
return v___x_173_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ex_stream(lean_object* v_a_174_, lean_object* v_name_175_, lean_object* v_i_176_){
_start:
{
lean_object* v___x_177_; lean_object* v___x_178_; lean_object* v___x_179_; lean_object* v___x_180_; uint8_t v___x_181_; lean_object* v___x_182_; lean_object* v___x_183_; lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; 
v___x_177_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__0));
v___x_178_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_179_ = lean_box(0);
v___x_180_ = lean_box(0);
v___x_181_ = 0;
v___x_182_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2, &lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2);
v___x_183_ = lean_unsigned_to_nat(0u);
v___x_184_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_185_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3, &lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3);
v___x_186_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3));
v___x_187_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
lean_inc_ref(v_name_175_);
v___x_188_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_188_, 0, v___x_177_);
lean_ctor_set(v___x_188_, 1, v___x_178_);
lean_ctor_set(v___x_188_, 2, v___x_179_);
lean_ctor_set(v___x_188_, 3, v___x_180_);
lean_ctor_set(v___x_188_, 4, v___x_180_);
lean_ctor_set(v___x_188_, 5, v___x_179_);
lean_ctor_set(v___x_188_, 6, v___x_179_);
lean_ctor_set(v___x_188_, 7, v___x_179_);
lean_ctor_set(v___x_188_, 8, v___x_179_);
lean_ctor_set(v___x_188_, 9, v___x_178_);
lean_ctor_set(v___x_188_, 10, v___x_179_);
lean_ctor_set(v___x_188_, 11, v___x_179_);
lean_ctor_set(v___x_188_, 12, v___x_179_);
lean_ctor_set(v___x_188_, 13, v___x_179_);
lean_ctor_set(v___x_188_, 14, v___x_179_);
lean_ctor_set(v___x_188_, 15, v___x_182_);
lean_ctor_set(v___x_188_, 16, v___x_179_);
lean_ctor_set(v___x_188_, 17, v___x_179_);
lean_ctor_set(v___x_188_, 18, v___x_179_);
lean_ctor_set(v___x_188_, 19, v___x_179_);
lean_ctor_set(v___x_188_, 20, v___x_179_);
lean_ctor_set(v___x_188_, 21, v___x_179_);
lean_ctor_set(v___x_188_, 22, v___x_179_);
lean_ctor_set(v___x_188_, 23, v___x_183_);
lean_ctor_set(v___x_188_, 24, v___x_179_);
lean_ctor_set(v___x_188_, 25, v___x_185_);
lean_ctor_set(v___x_188_, 26, v___x_184_);
lean_ctor_set(v___x_188_, 27, v_name_175_);
lean_ctor_set(v___x_188_, 28, v___x_186_);
lean_ctor_set(v___x_188_, 29, v___x_180_);
lean_ctor_set(v___x_188_, 30, v___x_179_);
lean_ctor_set(v___x_188_, 31, v___x_179_);
lean_ctor_set(v___x_188_, 32, v___x_179_);
lean_ctor_set(v___x_188_, 33, v___x_179_);
lean_ctor_set(v___x_188_, 34, v___x_187_);
lean_ctor_set(v___x_188_, 35, v___x_179_);
lean_ctor_set(v___x_188_, 36, v___x_179_);
lean_ctor_set_uint8(v___x_188_, sizeof(void*)*37, v___x_181_);
lean_ctor_set_uint8(v___x_188_, sizeof(void*)*37 + 1, v___x_181_);
lean_ctor_set_uint8(v___x_188_, sizeof(void*)*37 + 2, v___x_181_);
lean_ctor_set_uint8(v___x_188_, sizeof(void*)*37 + 3, v___x_181_);
lean_ctor_set_uint8(v___x_188_, sizeof(void*)*37 + 4, v___x_181_);
lean_ctor_set_uint8(v___x_188_, sizeof(void*)*37 + 5, v___x_181_);
lean_ctor_set_uint8(v___x_188_, sizeof(void*)*37 + 6, v___x_181_);
lean_ctor_set_uint8(v___x_188_, sizeof(void*)*37 + 7, v___x_181_);
lean_ctor_set_uint8(v___x_188_, sizeof(void*)*37 + 8, v___x_181_);
v___x_189_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_189_, 0, v_i_176_);
lean_ctor_set(v___x_189_, 1, v___x_180_);
v___x_190_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v___x_191_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2));
v___x_192_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_192_, 0, v_a_174_);
lean_ctor_set(v___x_192_, 1, v___x_190_);
lean_ctor_set(v___x_192_, 2, v___x_179_);
lean_ctor_set(v___x_192_, 3, v___x_191_);
lean_ctor_set(v___x_192_, 4, v___x_187_);
lean_ctor_set(v___x_192_, 5, v___x_179_);
v___x_193_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_193_, 0, v_name_175_);
v___x_194_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_194_, 0, v___x_188_);
lean_ctor_set(v___x_194_, 1, v___x_189_);
lean_ctor_set(v___x_194_, 2, v___x_179_);
lean_ctor_set(v___x_194_, 3, v___x_192_);
lean_ctor_set(v___x_194_, 4, v___x_193_);
return v___x_194_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_ranks(lean_object* v_x_240_){
_start:
{
if (lean_obj_tag(v_x_240_) == 0)
{
lean_object* v___x_241_; 
v___x_241_ = lean_box(0);
return v___x_241_;
}
else
{
lean_object* v_val_242_; lean_object* v___x_243_; lean_object* v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; lean_object* v___x_247_; lean_object* v___x_248_; lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; 
v_val_242_ = lean_ctor_get(v_x_240_, 0);
v___x_243_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__0));
lean_inc_n(v_val_242_, 3);
v___x_244_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_244_, 0, v___x_243_);
lean_ctor_set(v___x_244_, 1, v_val_242_);
v___x_245_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__6));
v___x_246_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_246_, 0, v___x_245_);
lean_ctor_set(v___x_246_, 1, v_val_242_);
v___x_247_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__10));
v___x_248_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_248_, 0, v___x_247_);
lean_ctor_set(v___x_248_, 1, v_val_242_);
v___x_249_ = lean_box(0);
v___x_250_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_250_, 0, v___x_248_);
lean_ctor_set(v___x_250_, 1, v___x_249_);
v___x_251_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_251_, 0, v___x_246_);
lean_ctor_set(v___x_251_, 1, v___x_250_);
v___x_252_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_252_, 0, v___x_244_);
lean_ctor_set(v___x_252_, 1, v___x_251_);
return v___x_252_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_ranks___boxed(lean_object* v_x_253_){
_start:
{
lean_object* v_res_254_; 
v_res_254_ = lp_TensorEngine_TensorEngine_Rules_MlpMuon_ranks(v_x_253_);
lean_dec(v_x_253_);
return v_res_254_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4(void){
_start:
{
lean_object* v___x_261_; lean_object* v___x_262_; 
v___x_261_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0);
v___x_262_ = l_Rat_neg(v___x_261_);
return v___x_262_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5(void){
_start:
{
lean_object* v___x_263_; lean_object* v___x_264_; 
v___x_263_ = lean_unsigned_to_nat(2u);
v___x_264_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_263_);
return v___x_264_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__6(void){
_start:
{
lean_object* v___x_265_; lean_object* v___x_266_; lean_object* v___x_267_; 
v___x_265_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5);
v___x_266_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4);
v___x_267_ = l_Rat_div(v___x_266_, v___x_265_);
return v___x_267_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7(void){
_start:
{
lean_object* v___x_268_; lean_object* v___x_269_; 
v___x_268_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__6, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__6);
v___x_269_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v___x_268_);
return v___x_269_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10(void){
_start:
{
lean_object* v___x_274_; lean_object* v___x_275_; 
v___x_274_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4);
v___x_275_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v___x_274_);
return v___x_275_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net(lean_object* v_rk_276_, lean_object* v_muH_277_){
_start:
{
lean_object* v___x_278_; lean_object* v___x_279_; lean_object* v___x_280_; lean_object* v_a_281_; lean_object* v___x_282_; lean_object* v___x_283_; lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; lean_object* v___x_288_; lean_object* v___x_289_; lean_object* v___x_290_; lean_object* v___x_291_; lean_object* v___x_292_; lean_object* v___x_293_; lean_object* v___x_294_; lean_object* v___x_295_; lean_object* v___x_296_; lean_object* v___x_297_; lean_object* v___x_298_; lean_object* v___x_299_; lean_object* v___x_300_; lean_object* v___x_301_; lean_object* v___x_302_; lean_object* v___x_303_; lean_object* v___x_304_; lean_object* v___x_305_; lean_object* v___x_306_; lean_object* v___x_307_; lean_object* v___x_308_; lean_object* v___x_309_; lean_object* v___x_310_; lean_object* v___x_311_; lean_object* v___x_312_; lean_object* v___x_313_; lean_object* v___x_314_; lean_object* v___x_315_; lean_object* v___x_316_; lean_object* v___x_317_; lean_object* v___x_318_; lean_object* v___x_319_; lean_object* v___x_320_; 
v___x_278_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__1));
v___x_279_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures));
v___x_280_ = lp_TensorEngine_TensorEngine_Rules_MlpMuon_ranks(v_rk_276_);
v_a_281_ = lp_TensorEngine_TensorEngine_Rules_Ex_assume(v___x_278_, v___x_279_, v___x_280_);
v___x_282_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__0));
v___x_283_ = lean_unsigned_to_nat(0u);
v___x_284_ = lean_box(0);
v___x_285_ = lean_unsigned_to_nat(1u);
v___x_286_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
lean_inc_ref_n(v_a_281_, 7);
v___x_287_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_281_, v___x_282_, v___x_283_, v___x_284_, v___x_286_, v___x_284_, v___x_284_, v___x_284_);
v___x_288_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__3));
v___x_289_ = lp_TensorEngine_TensorEngine_Rules_Ex_bias(v_a_281_, v___x_288_, v___x_285_, v___x_286_, v___x_284_);
v___x_290_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__0));
v___x_291_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__1));
v___x_292_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__2));
v___x_293_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__3));
v___x_294_ = lean_box(0);
v___x_295_ = lp_TensorEngine_TensorEngine_Rules_Ex_plain(v_a_281_, v___x_290_, v___x_291_, v___x_292_, v___x_293_, v___x_294_, v___x_294_, v___x_294_);
v___x_296_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__6));
v___x_297_ = lean_unsigned_to_nat(3u);
v___x_298_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7);
v___x_299_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_281_, v___x_296_, v___x_297_, v___x_286_, v___x_286_, v___x_298_, v_muH_277_, v___x_284_);
v___x_300_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__8));
v___x_301_ = lean_unsigned_to_nat(4u);
v___x_302_ = lp_TensorEngine_TensorEngine_Rules_Ex_bias(v_a_281_, v___x_300_, v___x_301_, v___x_286_, v___x_284_);
v___x_303_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__8));
v___x_304_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__9));
v___x_305_ = lp_TensorEngine_TensorEngine_Rules_Ex_plain(v_a_281_, v___x_290_, v___x_303_, v___x_304_, v___x_293_, v___x_294_, v___x_294_, v___x_294_);
v___x_306_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__10));
v___x_307_ = lean_unsigned_to_nat(6u);
v___x_308_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_309_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_281_, v___x_306_, v___x_307_, v___x_286_, v___x_284_, v___x_308_, v___x_308_, v___x_284_);
v___x_310_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__12));
v___x_311_ = lean_unsigned_to_nat(7u);
v___x_312_ = lp_TensorEngine_TensorEngine_Rules_Ex_bias(v_a_281_, v___x_310_, v___x_311_, v___x_284_, v___x_298_);
v___x_313_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_313_, 0, v___x_312_);
lean_ctor_set(v___x_313_, 1, v___x_284_);
v___x_314_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_314_, 0, v___x_309_);
lean_ctor_set(v___x_314_, 1, v___x_313_);
v___x_315_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_315_, 0, v___x_305_);
lean_ctor_set(v___x_315_, 1, v___x_314_);
v___x_316_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_316_, 0, v___x_302_);
lean_ctor_set(v___x_316_, 1, v___x_315_);
v___x_317_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_317_, 0, v___x_299_);
lean_ctor_set(v___x_317_, 1, v___x_316_);
v___x_318_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_318_, 0, v___x_295_);
lean_ctor_set(v___x_318_, 1, v___x_317_);
v___x_319_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_319_, 0, v___x_289_);
lean_ctor_set(v___x_319_, 1, v___x_318_);
v___x_320_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_320_, 0, v___x_287_);
lean_ctor_set(v___x_320_, 1, v___x_319_);
return v___x_320_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___boxed(lean_object* v_rk_321_, lean_object* v_muH_322_){
_start:
{
lean_object* v_res_323_; 
v_res_323_ = lp_TensorEngine_TensorEngine_Rules_MlpMuon_net(v_rk_321_, v_muH_322_);
lean_dec(v_rk_321_);
return v_res_323_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops___closed__0(void){
_start:
{
lean_object* v___x_324_; lean_object* v___x_325_; lean_object* v___x_326_; 
v___x_324_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7);
v___x_325_ = lean_box(0);
v___x_326_ = lp_TensorEngine_TensorEngine_Rules_MlpMuon_net(v___x_325_, v___x_324_);
return v___x_326_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops(void){
_start:
{
lean_object* v___x_327_; 
v___x_327_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops___closed__0);
return v___x_327_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__0(void){
_start:
{
lean_object* v___x_328_; lean_object* v___x_329_; 
v___x_328_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0);
v___x_329_ = lp_TensorEngine_TensorEngine_Rules_Ex_positions(v___x_328_);
return v___x_329_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__1(void){
_start:
{
lean_object* v___x_330_; lean_object* v___x_331_; 
v___x_330_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__0, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__0);
v___x_331_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_331_, 0, v___x_330_);
return v___x_331_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__2(void){
_start:
{
lean_object* v___x_332_; lean_object* v___x_333_; lean_object* v___x_334_; 
v___x_332_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_333_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__1, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__1);
v___x_334_ = lp_TensorEngine_TensorEngine_Rules_MlpMuon_net(v___x_333_, v___x_332_);
return v___x_334_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank(void){
_start:
{
lean_object* v___x_335_; 
v___x_335_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__2, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank___closed__2);
return v___x_335_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__39(void){
_start:
{
lean_object* v___x_427_; lean_object* v___x_428_; lean_object* v___x_429_; lean_object* v___x_430_; 
v___x_427_ = lean_box(0);
v___x_428_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__38));
v___x_429_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4));
v___x_430_ = lp_TensorEngine_TensorEngine_Rules_Ex_assume(v___x_429_, v___x_428_, v___x_427_);
return v___x_430_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions(void){
_start:
{
lean_object* v___x_431_; 
v___x_431_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__39, &lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__39_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__39);
return v___x_431_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__2(void){
_start:
{
lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; 
v___x_436_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_437_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2));
v___x_438_ = lean_box(0);
v___x_439_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v___x_440_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_441_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_441_, 0, v___x_440_);
lean_ctor_set(v___x_441_, 1, v___x_439_);
lean_ctor_set(v___x_441_, 2, v___x_438_);
lean_ctor_set(v___x_441_, 3, v___x_437_);
lean_ctor_set(v___x_441_, 4, v___x_436_);
lean_ctor_set(v___x_441_, 5, v___x_438_);
return v___x_441_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm(lean_object* v_name_442_, lean_object* v_i_443_){
_start:
{
lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___x_446_; lean_object* v___x_447_; uint8_t v___x_448_; lean_object* v___x_449_; lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_456_; lean_object* v___x_457_; lean_object* v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; 
v___x_444_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__0));
v___x_445_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
lean_inc_ref(v_name_442_);
v___x_446_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_446_, 0, v_name_442_);
v___x_447_ = lean_box(0);
v___x_448_ = 0;
v___x_449_ = lean_box(0);
v___x_450_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain___closed__1));
v___x_451_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2));
v___x_452_ = lean_unsigned_to_nat(0u);
v___x_453_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_454_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3, &lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3);
v___x_455_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3));
v___x_456_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_457_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_457_, 0, v___x_444_);
lean_ctor_set(v___x_457_, 1, v___x_445_);
lean_ctor_set(v___x_457_, 2, v___x_446_);
lean_ctor_set(v___x_457_, 3, v___x_447_);
lean_ctor_set(v___x_457_, 4, v___x_447_);
lean_ctor_set(v___x_457_, 5, v___x_449_);
lean_ctor_set(v___x_457_, 6, v___x_449_);
lean_ctor_set(v___x_457_, 7, v___x_449_);
lean_ctor_set(v___x_457_, 8, v___x_449_);
lean_ctor_set(v___x_457_, 9, v___x_450_);
lean_ctor_set(v___x_457_, 10, v___x_451_);
lean_ctor_set(v___x_457_, 11, v___x_449_);
lean_ctor_set(v___x_457_, 12, v___x_449_);
lean_ctor_set(v___x_457_, 13, v___x_449_);
lean_ctor_set(v___x_457_, 14, v___x_449_);
lean_ctor_set(v___x_457_, 15, v___x_449_);
lean_ctor_set(v___x_457_, 16, v___x_449_);
lean_ctor_set(v___x_457_, 17, v___x_449_);
lean_ctor_set(v___x_457_, 18, v___x_449_);
lean_ctor_set(v___x_457_, 19, v___x_449_);
lean_ctor_set(v___x_457_, 20, v___x_449_);
lean_ctor_set(v___x_457_, 21, v___x_449_);
lean_ctor_set(v___x_457_, 22, v___x_449_);
lean_ctor_set(v___x_457_, 23, v___x_452_);
lean_ctor_set(v___x_457_, 24, v___x_449_);
lean_ctor_set(v___x_457_, 25, v___x_454_);
lean_ctor_set(v___x_457_, 26, v___x_453_);
lean_ctor_set(v___x_457_, 27, v_name_442_);
lean_ctor_set(v___x_457_, 28, v___x_455_);
lean_ctor_set(v___x_457_, 29, v___x_447_);
lean_ctor_set(v___x_457_, 30, v___x_449_);
lean_ctor_set(v___x_457_, 31, v___x_449_);
lean_ctor_set(v___x_457_, 32, v___x_449_);
lean_ctor_set(v___x_457_, 33, v___x_449_);
lean_ctor_set(v___x_457_, 34, v___x_456_);
lean_ctor_set(v___x_457_, 35, v___x_449_);
lean_ctor_set(v___x_457_, 36, v___x_449_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37, v___x_448_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 1, v___x_448_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 2, v___x_448_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 3, v___x_448_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 4, v___x_448_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 5, v___x_448_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 6, v___x_448_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 7, v___x_448_);
lean_ctor_set_uint8(v___x_457_, sizeof(void*)*37 + 8, v___x_448_);
v___x_458_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_458_, 0, v_i_443_);
lean_ctor_set(v___x_458_, 1, v___x_447_);
v___x_459_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__1));
v___x_460_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__2, &lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__2);
v___x_461_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_461_, 0, v___x_457_);
lean_ctor_set(v___x_461_, 1, v___x_458_);
lean_ctor_set(v___x_461_, 2, v___x_459_);
lean_ctor_set(v___x_461_, 3, v___x_460_);
lean_ctor_set(v___x_461_, 4, v___x_449_);
return v___x_461_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__1(void){
_start:
{
lean_object* v___x_463_; lean_object* v___x_464_; lean_object* v___x_465_; 
v___x_463_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3, &lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__3);
v___x_464_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_465_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_465_, 0, v___x_464_);
lean_ctor_set(v___x_465_, 1, v___x_463_);
return v___x_465_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__2(void){
_start:
{
lean_object* v___x_466_; lean_object* v___x_467_; 
v___x_466_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__4);
v___x_467_ = lp_TensorEngine_TensorEngine_Rules_Ex_depth(v___x_466_);
return v___x_467_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__3(void){
_start:
{
lean_object* v___x_468_; lean_object* v___x_469_; 
v___x_468_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__2, &lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__2);
v___x_469_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_469_, 0, v___x_468_);
return v___x_469_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__4(void){
_start:
{
lean_object* v___x_470_; lean_object* v___x_471_; 
v___x_470_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__3, &lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__3);
v___x_471_ = lean_alloc_ctor(0, 3, 0);
lean_ctor_set(v___x_471_, 0, v___x_470_);
lean_ctor_set(v___x_471_, 1, v___x_470_);
lean_ctor_set(v___x_471_, 2, v___x_470_);
return v___x_471_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__5(void){
_start:
{
lean_object* v___x_472_; lean_object* v___x_473_; 
v___x_472_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__4, &lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__4);
v___x_473_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_473_, 0, v___x_472_);
return v___x_473_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__6(void){
_start:
{
lean_object* v___x_474_; lean_object* v___x_475_; lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; lean_object* v___x_479_; 
v___x_474_ = lean_box(0);
v___x_475_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_476_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2));
v___x_477_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v___x_478_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_479_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_479_, 0, v___x_478_);
lean_ctor_set(v___x_479_, 1, v___x_477_);
lean_ctor_set(v___x_479_, 2, v___x_476_);
lean_ctor_set(v___x_479_, 3, v___x_476_);
lean_ctor_set(v___x_479_, 4, v___x_475_);
lean_ctor_set(v___x_479_, 5, v___x_474_);
return v___x_479_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_Ngpt_residual(lean_object* v_name_482_, lean_object* v_step_483_, lean_object* v_i_484_, lean_object* v_j_485_){
_start:
{
lean_object* v___x_486_; lean_object* v___x_487_; lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; uint8_t v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; uint8_t v___x_495_; lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; lean_object* v___x_500_; lean_object* v___x_501_; lean_object* v___x_502_; lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; 
v___x_486_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__0));
v___x_487_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_488_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_488_, 0, v_step_483_);
v___x_489_ = lean_box(0);
v___x_490_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_491_ = 0;
v___x_492_ = lean_box(0);
v___x_493_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2, &lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2);
v___x_494_ = lean_unsigned_to_nat(0u);
v___x_495_ = 1;
v___x_496_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__1, &lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__1);
v___x_497_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3));
v___x_498_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_499_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_499_, 0, v___x_486_);
lean_ctor_set(v___x_499_, 1, v___x_487_);
lean_ctor_set(v___x_499_, 2, v___x_488_);
lean_ctor_set(v___x_499_, 3, v___x_489_);
lean_ctor_set(v___x_499_, 4, v___x_490_);
lean_ctor_set(v___x_499_, 5, v___x_492_);
lean_ctor_set(v___x_499_, 6, v___x_492_);
lean_ctor_set(v___x_499_, 7, v___x_492_);
lean_ctor_set(v___x_499_, 8, v___x_492_);
lean_ctor_set(v___x_499_, 9, v___x_487_);
lean_ctor_set(v___x_499_, 10, v___x_492_);
lean_ctor_set(v___x_499_, 11, v___x_492_);
lean_ctor_set(v___x_499_, 12, v___x_492_);
lean_ctor_set(v___x_499_, 13, v___x_492_);
lean_ctor_set(v___x_499_, 14, v___x_492_);
lean_ctor_set(v___x_499_, 15, v___x_493_);
lean_ctor_set(v___x_499_, 16, v___x_492_);
lean_ctor_set(v___x_499_, 17, v___x_492_);
lean_ctor_set(v___x_499_, 18, v___x_492_);
lean_ctor_set(v___x_499_, 19, v___x_492_);
lean_ctor_set(v___x_499_, 20, v___x_492_);
lean_ctor_set(v___x_499_, 21, v___x_492_);
lean_ctor_set(v___x_499_, 22, v___x_492_);
lean_ctor_set(v___x_499_, 23, v___x_494_);
lean_ctor_set(v___x_499_, 24, v___x_492_);
lean_ctor_set(v___x_499_, 25, v___x_496_);
lean_ctor_set(v___x_499_, 26, v___x_490_);
lean_ctor_set(v___x_499_, 27, v_name_482_);
lean_ctor_set(v___x_499_, 28, v___x_497_);
lean_ctor_set(v___x_499_, 29, v___x_489_);
lean_ctor_set(v___x_499_, 30, v___x_492_);
lean_ctor_set(v___x_499_, 31, v___x_492_);
lean_ctor_set(v___x_499_, 32, v___x_492_);
lean_ctor_set(v___x_499_, 33, v___x_492_);
lean_ctor_set(v___x_499_, 34, v___x_498_);
lean_ctor_set(v___x_499_, 35, v___x_492_);
lean_ctor_set(v___x_499_, 36, v___x_492_);
lean_ctor_set_uint8(v___x_499_, sizeof(void*)*37, v___x_491_);
lean_ctor_set_uint8(v___x_499_, sizeof(void*)*37 + 1, v___x_491_);
lean_ctor_set_uint8(v___x_499_, sizeof(void*)*37 + 2, v___x_495_);
lean_ctor_set_uint8(v___x_499_, sizeof(void*)*37 + 3, v___x_491_);
lean_ctor_set_uint8(v___x_499_, sizeof(void*)*37 + 4, v___x_491_);
lean_ctor_set_uint8(v___x_499_, sizeof(void*)*37 + 5, v___x_491_);
lean_ctor_set_uint8(v___x_499_, sizeof(void*)*37 + 6, v___x_491_);
lean_ctor_set_uint8(v___x_499_, sizeof(void*)*37 + 7, v___x_491_);
lean_ctor_set_uint8(v___x_499_, sizeof(void*)*37 + 8, v___x_491_);
v___x_500_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_500_, 0, v_j_485_);
lean_ctor_set(v___x_500_, 1, v___x_489_);
v___x_501_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_501_, 0, v_i_484_);
lean_ctor_set(v___x_501_, 1, v___x_500_);
v___x_502_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__5, &lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__5);
v___x_503_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__6, &lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__6);
v___x_504_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__7));
v___x_505_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_505_, 0, v___x_499_);
lean_ctor_set(v___x_505_, 1, v___x_501_);
lean_ctor_set(v___x_505_, 2, v___x_502_);
lean_ctor_set(v___x_505_, 3, v___x_503_);
lean_ctor_set(v___x_505_, 4, v___x_504_);
return v___x_505_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__0(void){
_start:
{
lean_object* v___x_506_; lean_object* v___x_507_; lean_object* v___x_508_; lean_object* v___x_509_; lean_object* v_a_510_; lean_object* v___x_511_; 
v___x_506_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_507_ = lean_box(0);
v___x_508_ = lean_unsigned_to_nat(0u);
v___x_509_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__0));
v_a_510_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_511_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_510_, v___x_509_, v___x_508_, v___x_507_, v___x_506_, v___x_507_, v___x_507_, v___x_507_);
return v___x_511_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__2(void){
_start:
{
lean_object* v___x_513_; lean_object* v___x_514_; lean_object* v___x_515_; lean_object* v___x_516_; lean_object* v_a_517_; lean_object* v___x_518_; 
v___x_513_ = lean_box(0);
v___x_514_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_515_ = lean_unsigned_to_nat(1u);
v___x_516_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__1));
v_a_517_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_518_ = lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain(v_a_517_, v___x_516_, v___x_515_, v___x_514_, v___x_513_);
return v___x_518_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__3(void){
_start:
{
lean_object* v___x_519_; lean_object* v___x_520_; lean_object* v_a_521_; lean_object* v___x_522_; 
v___x_519_ = lean_unsigned_to_nat(2u);
v___x_520_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__0));
v_a_521_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_522_ = lp_TensorEngine_TensorEngine_Rules_Ex_stream(v_a_521_, v___x_520_, v___x_519_);
return v___x_522_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__4(void){
_start:
{
lean_object* v___x_523_; lean_object* v___x_524_; lean_object* v___x_525_; lean_object* v___x_526_; lean_object* v___x_527_; lean_object* v___x_528_; lean_object* v_a_529_; lean_object* v___x_530_; 
v___x_523_ = lean_box(0);
v___x_524_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_525_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7);
v___x_526_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_527_ = lean_unsigned_to_nat(3u);
v___x_528_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__2));
v_a_529_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_530_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_529_, v___x_528_, v___x_527_, v___x_526_, v___x_526_, v___x_525_, v___x_524_, v___x_523_);
return v___x_530_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__5(void){
_start:
{
lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; lean_object* v___x_534_; lean_object* v___x_535_; lean_object* v___x_536_; lean_object* v_a_537_; lean_object* v___x_538_; 
v___x_531_ = lean_box(0);
v___x_532_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_533_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7);
v___x_534_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_535_ = lean_unsigned_to_nat(3u);
v___x_536_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__4));
v_a_537_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_538_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_537_, v___x_536_, v___x_535_, v___x_534_, v___x_534_, v___x_533_, v___x_532_, v___x_531_);
return v___x_538_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__6(void){
_start:
{
lean_object* v___x_539_; lean_object* v___x_540_; lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_544_; lean_object* v_a_545_; lean_object* v___x_546_; 
v___x_539_ = lean_box(0);
v___x_540_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_541_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7);
v___x_542_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_543_ = lean_unsigned_to_nat(3u);
v___x_544_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__6));
v_a_545_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_546_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_545_, v___x_544_, v___x_543_, v___x_542_, v___x_542_, v___x_541_, v___x_540_, v___x_539_);
return v___x_546_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__7(void){
_start:
{
lean_object* v___x_547_; lean_object* v___x_548_; lean_object* v___x_549_; 
v___x_547_ = lean_unsigned_to_nat(4u);
v___x_548_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__8));
v___x_549_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm(v___x_548_, v___x_547_);
return v___x_549_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__8(void){
_start:
{
lean_object* v___x_550_; lean_object* v___x_551_; lean_object* v___x_552_; 
v___x_550_ = lean_unsigned_to_nat(5u);
v___x_551_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__10));
v___x_552_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm(v___x_551_, v___x_550_);
return v___x_552_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__13(void){
_start:
{
lean_object* v___x_561_; lean_object* v___x_562_; lean_object* v___x_563_; lean_object* v___x_564_; lean_object* v___x_565_; lean_object* v_a_566_; lean_object* v___x_567_; 
v___x_561_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2));
v___x_562_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_563_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__12));
v___x_564_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__10));
v___x_565_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__9));
v_a_566_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_567_ = lp_TensorEngine_TensorEngine_Rules_Ex_plain(v_a_566_, v___x_565_, v___x_564_, v___x_563_, v___x_562_, v___x_561_, v___x_561_, v___x_561_);
return v___x_567_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__17(void){
_start:
{
lean_object* v___x_573_; lean_object* v___x_574_; lean_object* v___x_575_; lean_object* v___x_576_; lean_object* v___x_577_; lean_object* v___x_578_; lean_object* v_a_579_; lean_object* v___x_580_; 
v___x_573_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2));
v___x_574_ = lean_box(0);
v___x_575_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_576_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__16));
v___x_577_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__15));
v___x_578_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__14));
v_a_579_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_580_ = lp_TensorEngine_TensorEngine_Rules_Ex_plain(v_a_579_, v___x_578_, v___x_577_, v___x_576_, v___x_575_, v___x_574_, v___x_573_, v___x_574_);
return v___x_580_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__22(void){
_start:
{
lean_object* v___x_589_; lean_object* v___x_590_; lean_object* v___x_591_; lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v_a_595_; lean_object* v___x_596_; 
v___x_589_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__2));
v___x_590_ = lean_box(0);
v___x_591_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_592_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__21));
v___x_593_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__19));
v___x_594_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__18));
v_a_595_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_596_ = lp_TensorEngine_TensorEngine_Rules_Ex_plain(v_a_595_, v___x_594_, v___x_593_, v___x_592_, v___x_591_, v___x_590_, v___x_589_, v___x_590_);
return v___x_596_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__26(void){
_start:
{
lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v_a_607_; lean_object* v___x_608_; 
v___x_602_ = lean_box(0);
v___x_603_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_604_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__25));
v___x_605_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__24));
v___x_606_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__23));
v_a_607_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_608_ = lp_TensorEngine_TensorEngine_Rules_Ex_plain(v_a_607_, v___x_606_, v___x_605_, v___x_604_, v___x_603_, v___x_602_, v___x_602_, v___x_602_);
return v___x_608_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__27(void){
_start:
{
lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v_a_615_; lean_object* v___x_616_; 
v___x_609_ = lean_box(0);
v___x_610_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_611_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7);
v___x_612_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_613_ = lean_unsigned_to_nat(12u);
v___x_614_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__12));
v_a_615_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_616_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_615_, v___x_614_, v___x_613_, v___x_612_, v___x_612_, v___x_611_, v___x_610_, v___x_609_);
return v___x_616_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__29(void){
_start:
{
lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v_a_622_; lean_object* v___x_623_; 
v___x_618_ = lean_box(0);
v___x_619_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_620_ = lean_unsigned_to_nat(13u);
v___x_621_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__28));
v_a_622_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_623_ = lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain(v_a_622_, v___x_621_, v___x_620_, v___x_619_, v___x_618_);
return v___x_623_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__31(void){
_start:
{
lean_object* v___x_625_; lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; 
v___x_625_ = lean_unsigned_to_nat(14u);
v___x_626_ = lean_unsigned_to_nat(3u);
v___x_627_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__14));
v___x_628_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__30));
v___x_629_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_residual(v___x_628_, v___x_627_, v___x_626_, v___x_625_);
return v___x_629_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__32(void){
_start:
{
lean_object* v___x_630_; lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v_a_636_; lean_object* v___x_637_; 
v___x_630_ = lean_box(0);
v___x_631_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_632_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7);
v___x_633_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_634_ = lean_unsigned_to_nat(15u);
v___x_635_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__16));
v_a_636_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_637_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_636_, v___x_635_, v___x_634_, v___x_633_, v___x_633_, v___x_632_, v___x_631_, v___x_630_);
return v___x_637_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__35(void){
_start:
{
lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; lean_object* v_a_646_; lean_object* v___x_647_; 
v___x_642_ = lean_box(0);
v___x_643_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__34));
v___x_644_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__33));
v___x_645_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__0));
v_a_646_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_647_ = lp_TensorEngine_TensorEngine_Rules_Ex_plain(v_a_646_, v___x_645_, v___x_645_, v___x_644_, v___x_643_, v___x_642_, v___x_642_, v___x_642_);
return v___x_647_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__36(void){
_start:
{
lean_object* v___x_648_; lean_object* v___x_649_; lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v_a_654_; lean_object* v___x_655_; 
v___x_648_ = lean_box(0);
v___x_649_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_650_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7);
v___x_651_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_652_ = lean_unsigned_to_nat(17u);
v___x_653_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__18));
v_a_654_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_655_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_654_, v___x_653_, v___x_652_, v___x_651_, v___x_651_, v___x_650_, v___x_649_, v___x_648_);
return v___x_655_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__38(void){
_start:
{
lean_object* v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v_a_661_; lean_object* v___x_662_; 
v___x_657_ = lean_box(0);
v___x_658_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_659_ = lean_unsigned_to_nat(18u);
v___x_660_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__37));
v_a_661_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_662_ = lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain(v_a_661_, v___x_660_, v___x_659_, v___x_658_, v___x_657_);
return v___x_662_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__40(void){
_start:
{
lean_object* v___x_664_; lean_object* v___x_665_; lean_object* v___x_666_; lean_object* v___x_667_; lean_object* v___x_668_; 
v___x_664_ = lean_unsigned_to_nat(19u);
v___x_665_ = lean_unsigned_to_nat(15u);
v___x_666_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__20));
v___x_667_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__39));
v___x_668_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_residual(v___x_667_, v___x_666_, v___x_665_, v___x_664_);
return v___x_668_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__41(void){
_start:
{
lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; lean_object* v___x_672_; lean_object* v___x_673_; lean_object* v_a_674_; lean_object* v___x_675_; 
v___x_669_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_670_ = lean_box(0);
v___x_671_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_672_ = lean_unsigned_to_nat(20u);
v___x_673_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions___closed__22));
v_a_674_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_675_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_674_, v___x_673_, v___x_672_, v___x_671_, v___x_670_, v___x_669_, v___x_669_, v___x_670_);
return v___x_675_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__47(void){
_start:
{
lean_object* v___x_696_; lean_object* v___x_697_; 
v___x_696_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__7);
v___x_697_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_697_, 0, v___x_696_);
return v___x_697_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__48(void){
_start:
{
lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; lean_object* v___x_701_; lean_object* v_a_702_; lean_object* v___x_703_; 
v___x_698_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_699_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__47, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__47_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__47);
v___x_700_ = lean_box(0);
v___x_701_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v_a_702_ = lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions;
v___x_703_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_703_, 0, v_a_702_);
lean_ctor_set(v___x_703_, 1, v___x_701_);
lean_ctor_set(v___x_703_, 2, v___x_700_);
lean_ctor_set(v___x_703_, 3, v___x_699_);
lean_ctor_set(v___x_703_, 4, v___x_698_);
lean_ctor_set(v___x_703_, 5, v___x_700_);
return v___x_703_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__49(void){
_start:
{
lean_object* v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; 
v___x_704_ = lean_box(0);
v___x_705_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__48, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__48_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__48);
v___x_706_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_headNorm___closed__1));
v___x_707_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__46));
v___x_708_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__45));
v___x_709_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_709_, 0, v___x_708_);
lean_ctor_set(v___x_709_, 1, v___x_707_);
lean_ctor_set(v___x_709_, 2, v___x_706_);
lean_ctor_set(v___x_709_, 3, v___x_705_);
lean_ctor_set(v___x_709_, 4, v___x_704_);
return v___x_709_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__50(void){
_start:
{
lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; 
v___x_710_ = lean_box(0);
v___x_711_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__49, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__49_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__49);
v___x_712_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_712_, 0, v___x_711_);
lean_ctor_set(v___x_712_, 1, v___x_710_);
return v___x_712_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__51(void){
_start:
{
lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; 
v___x_713_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__50, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__50_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__50);
v___x_714_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__41, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__41_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__41);
v___x_715_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_715_, 0, v___x_714_);
lean_ctor_set(v___x_715_, 1, v___x_713_);
return v___x_715_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__52(void){
_start:
{
lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; 
v___x_716_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__51, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__51_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__51);
v___x_717_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__40, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__40);
v___x_718_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_718_, 0, v___x_717_);
lean_ctor_set(v___x_718_, 1, v___x_716_);
return v___x_718_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__53(void){
_start:
{
lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; 
v___x_719_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__52, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__52_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__52);
v___x_720_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__38, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__38_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__38);
v___x_721_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_721_, 0, v___x_720_);
lean_ctor_set(v___x_721_, 1, v___x_719_);
return v___x_721_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__54(void){
_start:
{
lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v___x_724_; 
v___x_722_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__53, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__53_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__53);
v___x_723_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__36, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__36_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__36);
v___x_724_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_724_, 0, v___x_723_);
lean_ctor_set(v___x_724_, 1, v___x_722_);
return v___x_724_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__55(void){
_start:
{
lean_object* v___x_725_; lean_object* v___x_726_; lean_object* v___x_727_; 
v___x_725_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__54, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__54_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__54);
v___x_726_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__35, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__35_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__35);
v___x_727_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_727_, 0, v___x_726_);
lean_ctor_set(v___x_727_, 1, v___x_725_);
return v___x_727_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__56(void){
_start:
{
lean_object* v___x_728_; lean_object* v___x_729_; lean_object* v___x_730_; 
v___x_728_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__55, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__55_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__55);
v___x_729_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__32, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__32);
v___x_730_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_730_, 0, v___x_729_);
lean_ctor_set(v___x_730_, 1, v___x_728_);
return v___x_730_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__57(void){
_start:
{
lean_object* v___x_731_; lean_object* v___x_732_; lean_object* v___x_733_; 
v___x_731_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__56, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__56_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__56);
v___x_732_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__31, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__31);
v___x_733_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_733_, 0, v___x_732_);
lean_ctor_set(v___x_733_, 1, v___x_731_);
return v___x_733_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__58(void){
_start:
{
lean_object* v___x_734_; lean_object* v___x_735_; lean_object* v___x_736_; 
v___x_734_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__57, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__57_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__57);
v___x_735_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__29, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__29);
v___x_736_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_736_, 0, v___x_735_);
lean_ctor_set(v___x_736_, 1, v___x_734_);
return v___x_736_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__59(void){
_start:
{
lean_object* v___x_737_; lean_object* v___x_738_; lean_object* v___x_739_; 
v___x_737_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__58, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__58_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__58);
v___x_738_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__27, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__27);
v___x_739_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_739_, 0, v___x_738_);
lean_ctor_set(v___x_739_, 1, v___x_737_);
return v___x_739_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__60(void){
_start:
{
lean_object* v___x_740_; lean_object* v___x_741_; lean_object* v___x_742_; 
v___x_740_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__59, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__59_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__59);
v___x_741_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__26, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__26_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__26);
v___x_742_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_742_, 0, v___x_741_);
lean_ctor_set(v___x_742_, 1, v___x_740_);
return v___x_742_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__61(void){
_start:
{
lean_object* v___x_743_; lean_object* v___x_744_; lean_object* v___x_745_; 
v___x_743_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__60, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__60_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__60);
v___x_744_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__22, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__22);
v___x_745_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_745_, 0, v___x_744_);
lean_ctor_set(v___x_745_, 1, v___x_743_);
return v___x_745_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__62(void){
_start:
{
lean_object* v___x_746_; lean_object* v___x_747_; lean_object* v___x_748_; 
v___x_746_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__61, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__61_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__61);
v___x_747_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__17, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__17);
v___x_748_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_748_, 0, v___x_747_);
lean_ctor_set(v___x_748_, 1, v___x_746_);
return v___x_748_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__63(void){
_start:
{
lean_object* v___x_749_; lean_object* v___x_750_; lean_object* v___x_751_; 
v___x_749_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__62, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__62_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__62);
v___x_750_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__13, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__13);
v___x_751_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_751_, 0, v___x_750_);
lean_ctor_set(v___x_751_, 1, v___x_749_);
return v___x_751_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__64(void){
_start:
{
lean_object* v___x_752_; lean_object* v___x_753_; lean_object* v___x_754_; 
v___x_752_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__63, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__63_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__63);
v___x_753_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__8);
v___x_754_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_754_, 0, v___x_753_);
lean_ctor_set(v___x_754_, 1, v___x_752_);
return v___x_754_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__65(void){
_start:
{
lean_object* v___x_755_; lean_object* v___x_756_; lean_object* v___x_757_; 
v___x_755_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__64, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__64_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__64);
v___x_756_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__7);
v___x_757_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_757_, 0, v___x_756_);
lean_ctor_set(v___x_757_, 1, v___x_755_);
return v___x_757_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__66(void){
_start:
{
lean_object* v___x_758_; lean_object* v___x_759_; lean_object* v___x_760_; 
v___x_758_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__65, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__65_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__65);
v___x_759_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__6);
v___x_760_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_760_, 0, v___x_759_);
lean_ctor_set(v___x_760_, 1, v___x_758_);
return v___x_760_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__67(void){
_start:
{
lean_object* v___x_761_; lean_object* v___x_762_; lean_object* v___x_763_; 
v___x_761_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__66, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__66_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__66);
v___x_762_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__5, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__5);
v___x_763_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_763_, 0, v___x_762_);
lean_ctor_set(v___x_763_, 1, v___x_761_);
return v___x_763_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__68(void){
_start:
{
lean_object* v___x_764_; lean_object* v___x_765_; lean_object* v___x_766_; 
v___x_764_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__67, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__67_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__67);
v___x_765_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__4, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__4);
v___x_766_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_766_, 0, v___x_765_);
lean_ctor_set(v___x_766_, 1, v___x_764_);
return v___x_766_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__69(void){
_start:
{
lean_object* v___x_767_; lean_object* v___x_768_; lean_object* v___x_769_; 
v___x_767_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__68, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__68_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__68);
v___x_768_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__3, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__3);
v___x_769_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_769_, 0, v___x_768_);
lean_ctor_set(v___x_769_, 1, v___x_767_);
return v___x_769_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__70(void){
_start:
{
lean_object* v___x_770_; lean_object* v___x_771_; lean_object* v___x_772_; 
v___x_770_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__69, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__69_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__69);
v___x_771_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__2);
v___x_772_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_772_, 0, v___x_771_);
lean_ctor_set(v___x_772_, 1, v___x_770_);
return v___x_772_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__71(void){
_start:
{
lean_object* v___x_773_; lean_object* v___x_774_; lean_object* v___x_775_; 
v___x_773_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__70, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__70_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__70);
v___x_774_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__0);
v___x_775_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_775_, 0, v___x_774_);
lean_ctor_set(v___x_775_, 1, v___x_773_);
return v___x_775_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops(void){
_start:
{
lean_object* v___x_776_; 
v___x_776_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__71, &lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__71_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops___closed__71);
return v___x_776_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0(void){
_start:
{
lean_object* v___x_777_; lean_object* v___x_778_; lean_object* v_a_779_; 
v___x_777_ = lean_box(0);
v___x_778_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_assume___closed__2));
v_a_779_ = lp_TensorEngine_TensorEngine_Rules_Ex_assume(v___x_778_, v___x_777_, v___x_777_);
return v_a_779_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__2(void){
_start:
{
lean_object* v___x_781_; lean_object* v___x_782_; lean_object* v_a_783_; lean_object* v___x_784_; 
v___x_781_ = lean_unsigned_to_nat(1u);
v___x_782_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__0));
v_a_783_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0);
v___x_784_ = lp_TensorEngine_TensorEngine_Rules_Ex_stream(v_a_783_, v___x_782_, v___x_781_);
return v___x_784_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__4(void){
_start:
{
lean_object* v___x_786_; lean_object* v___x_787_; lean_object* v___x_788_; 
v___x_786_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5);
v___x_787_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__0);
v___x_788_ = l_Rat_div(v___x_787_, v___x_786_);
return v___x_788_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5(void){
_start:
{
lean_object* v___x_789_; lean_object* v___x_790_; 
v___x_789_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__4, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__4_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__4);
v___x_790_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v___x_789_);
return v___x_790_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__6(void){
_start:
{
lean_object* v___x_791_; lean_object* v___x_792_; 
v___x_791_ = lean_unsigned_to_nat(3u);
v___x_792_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_791_);
return v___x_792_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__7(void){
_start:
{
lean_object* v___x_793_; lean_object* v___x_794_; 
v___x_793_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__6, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__6_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__6);
v___x_794_ = l_Rat_neg(v___x_793_);
return v___x_794_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__8(void){
_start:
{
lean_object* v___x_795_; lean_object* v___x_796_; lean_object* v___x_797_; 
v___x_795_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__5);
v___x_796_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__7);
v___x_797_ = l_Rat_div(v___x_796_, v___x_795_);
return v___x_797_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__9(void){
_start:
{
lean_object* v___x_798_; lean_object* v___x_799_; 
v___x_798_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__8);
v___x_799_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v___x_798_);
return v___x_799_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__10(void){
_start:
{
lean_object* v___x_800_; lean_object* v___x_801_; 
v___x_800_ = lean_unsigned_to_nat(100u);
v___x_801_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_800_);
return v___x_801_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__11(void){
_start:
{
lean_object* v___x_802_; lean_object* v___x_803_; 
v___x_802_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__10);
v___x_803_ = l_Rat_neg(v___x_802_);
return v___x_803_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12(void){
_start:
{
lean_object* v___x_804_; lean_object* v___x_805_; 
v___x_804_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__11, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__11);
v___x_805_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v___x_804_);
return v___x_805_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__13(void){
_start:
{
lean_object* v___x_806_; lean_object* v___x_807_; lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; lean_object* v___x_811_; lean_object* v___x_812_; lean_object* v_a_813_; lean_object* v___x_814_; 
v___x_806_ = lean_box(0);
v___x_807_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12);
v___x_808_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__9);
v___x_809_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5);
v___x_810_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_811_ = lean_unsigned_to_nat(2u);
v___x_812_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__3));
v_a_813_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0);
v___x_814_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_813_, v___x_812_, v___x_811_, v___x_810_, v___x_809_, v___x_808_, v___x_807_, v___x_806_);
return v___x_814_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__15(void){
_start:
{
lean_object* v___x_816_; lean_object* v___x_817_; lean_object* v___x_818_; lean_object* v___x_819_; lean_object* v_a_820_; lean_object* v___x_821_; 
v___x_816_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_817_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5);
v___x_818_ = lean_unsigned_to_nat(3u);
v___x_819_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__14));
v_a_820_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0);
v___x_821_ = lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain(v_a_820_, v___x_819_, v___x_818_, v___x_817_, v___x_816_);
return v___x_821_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__17(void){
_start:
{
lean_object* v___x_823_; lean_object* v___x_824_; 
v___x_823_ = lean_unsigned_to_nat(8u);
v___x_824_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_823_);
return v___x_824_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__18(void){
_start:
{
lean_object* v___x_825_; lean_object* v___x_826_; lean_object* v___x_827_; 
v___x_825_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__17, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__17);
v___x_826_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__7);
v___x_827_ = l_Rat_div(v___x_826_, v___x_825_);
return v___x_827_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__19(void){
_start:
{
lean_object* v___x_828_; lean_object* v___x_829_; 
v___x_828_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__18, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__18_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__18);
v___x_829_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v___x_828_);
return v___x_829_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__20(void){
_start:
{
lean_object* v___x_830_; lean_object* v___x_831_; lean_object* v___x_832_; lean_object* v___x_833_; lean_object* v___x_834_; lean_object* v___x_835_; lean_object* v___x_836_; lean_object* v_a_837_; lean_object* v___x_838_; 
v___x_830_ = lean_box(0);
v___x_831_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12);
v___x_832_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__19, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__19);
v___x_833_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_834_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__5);
v___x_835_ = lean_unsigned_to_nat(4u);
v___x_836_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__16));
v_a_837_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0);
v___x_838_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_837_, v___x_836_, v___x_835_, v___x_834_, v___x_833_, v___x_832_, v___x_831_, v___x_830_);
return v___x_838_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__21(void){
_start:
{
lean_object* v___x_839_; lean_object* v___x_840_; lean_object* v___x_841_; 
v___x_839_ = lean_box(0);
v___x_840_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_841_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_841_, 0, v___x_840_);
lean_ctor_set(v___x_841_, 1, v___x_839_);
return v___x_841_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__22(void){
_start:
{
lean_object* v___x_842_; lean_object* v___x_843_; lean_object* v___x_844_; 
v___x_842_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__21, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__21);
v___x_843_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_844_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_844_, 0, v___x_843_);
lean_ctor_set(v___x_844_, 1, v___x_842_);
return v___x_844_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__24(void){
_start:
{
lean_object* v___x_846_; lean_object* v___x_847_; lean_object* v___x_848_; lean_object* v___x_849_; lean_object* v___x_850_; lean_object* v___x_851_; lean_object* v___x_852_; uint8_t v___x_853_; lean_object* v___x_854_; lean_object* v___x_855_; lean_object* v___x_856_; lean_object* v___x_857_; lean_object* v___x_858_; 
v___x_846_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_847_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3));
v___x_848_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__23));
v___x_849_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_850_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__22, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__22);
v___x_851_ = lean_unsigned_to_nat(0u);
v___x_852_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2, &lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_Ex_stream___closed__2);
v___x_853_ = 0;
v___x_854_ = lean_box(0);
v___x_855_ = lean_box(0);
v___x_856_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_857_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__0));
v___x_858_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_858_, 0, v___x_857_);
lean_ctor_set(v___x_858_, 1, v___x_856_);
lean_ctor_set(v___x_858_, 2, v___x_855_);
lean_ctor_set(v___x_858_, 3, v___x_854_);
lean_ctor_set(v___x_858_, 4, v___x_854_);
lean_ctor_set(v___x_858_, 5, v___x_855_);
lean_ctor_set(v___x_858_, 6, v___x_855_);
lean_ctor_set(v___x_858_, 7, v___x_855_);
lean_ctor_set(v___x_858_, 8, v___x_855_);
lean_ctor_set(v___x_858_, 9, v___x_856_);
lean_ctor_set(v___x_858_, 10, v___x_855_);
lean_ctor_set(v___x_858_, 11, v___x_855_);
lean_ctor_set(v___x_858_, 12, v___x_855_);
lean_ctor_set(v___x_858_, 13, v___x_855_);
lean_ctor_set(v___x_858_, 14, v___x_855_);
lean_ctor_set(v___x_858_, 15, v___x_852_);
lean_ctor_set(v___x_858_, 16, v___x_855_);
lean_ctor_set(v___x_858_, 17, v___x_855_);
lean_ctor_set(v___x_858_, 18, v___x_855_);
lean_ctor_set(v___x_858_, 19, v___x_855_);
lean_ctor_set(v___x_858_, 20, v___x_855_);
lean_ctor_set(v___x_858_, 21, v___x_855_);
lean_ctor_set(v___x_858_, 22, v___x_855_);
lean_ctor_set(v___x_858_, 23, v___x_851_);
lean_ctor_set(v___x_858_, 24, v___x_855_);
lean_ctor_set(v___x_858_, 25, v___x_850_);
lean_ctor_set(v___x_858_, 26, v___x_849_);
lean_ctor_set(v___x_858_, 27, v___x_848_);
lean_ctor_set(v___x_858_, 28, v___x_847_);
lean_ctor_set(v___x_858_, 29, v___x_854_);
lean_ctor_set(v___x_858_, 30, v___x_855_);
lean_ctor_set(v___x_858_, 31, v___x_855_);
lean_ctor_set(v___x_858_, 32, v___x_855_);
lean_ctor_set(v___x_858_, 33, v___x_855_);
lean_ctor_set(v___x_858_, 34, v___x_846_);
lean_ctor_set(v___x_858_, 35, v___x_855_);
lean_ctor_set(v___x_858_, 36, v___x_855_);
lean_ctor_set_uint8(v___x_858_, sizeof(void*)*37, v___x_853_);
lean_ctor_set_uint8(v___x_858_, sizeof(void*)*37 + 1, v___x_853_);
lean_ctor_set_uint8(v___x_858_, sizeof(void*)*37 + 2, v___x_853_);
lean_ctor_set_uint8(v___x_858_, sizeof(void*)*37 + 3, v___x_853_);
lean_ctor_set_uint8(v___x_858_, sizeof(void*)*37 + 4, v___x_853_);
lean_ctor_set_uint8(v___x_858_, sizeof(void*)*37 + 5, v___x_853_);
lean_ctor_set_uint8(v___x_858_, sizeof(void*)*37 + 6, v___x_853_);
lean_ctor_set_uint8(v___x_858_, sizeof(void*)*37 + 7, v___x_853_);
lean_ctor_set_uint8(v___x_858_, sizeof(void*)*37 + 8, v___x_853_);
return v___x_858_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__28(void){
_start:
{
lean_object* v___x_867_; lean_object* v___x_868_; lean_object* v___x_869_; lean_object* v___x_870_; lean_object* v___x_871_; lean_object* v_a_872_; lean_object* v___x_873_; 
v___x_867_ = lean_box(0);
v___x_868_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_869_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__27));
v___x_870_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__3, &lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__3);
v___x_871_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v_a_872_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0);
v___x_873_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_873_, 0, v_a_872_);
lean_ctor_set(v___x_873_, 1, v___x_871_);
lean_ctor_set(v___x_873_, 2, v___x_870_);
lean_ctor_set(v___x_873_, 3, v___x_869_);
lean_ctor_set(v___x_873_, 4, v___x_868_);
lean_ctor_set(v___x_873_, 5, v___x_867_);
return v___x_873_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__29(void){
_start:
{
lean_object* v___x_874_; lean_object* v___x_875_; lean_object* v___x_876_; lean_object* v___x_877_; lean_object* v___x_878_; lean_object* v___x_879_; 
v___x_874_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ngpt_residual___closed__7));
v___x_875_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__28, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__28_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__28);
v___x_876_ = lean_box(0);
v___x_877_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__26));
v___x_878_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__24, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__24);
v___x_879_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_879_, 0, v___x_878_);
lean_ctor_set(v___x_879_, 1, v___x_877_);
lean_ctor_set(v___x_879_, 2, v___x_876_);
lean_ctor_set(v___x_879_, 3, v___x_875_);
lean_ctor_set(v___x_879_, 4, v___x_874_);
return v___x_879_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__30(void){
_start:
{
lean_object* v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; lean_object* v___x_883_; lean_object* v___x_884_; lean_object* v___x_885_; lean_object* v_a_886_; lean_object* v___x_887_; 
v___x_880_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__12);
v___x_881_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_882_ = lean_box(0);
v___x_883_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_884_ = lean_unsigned_to_nat(6u);
v___x_885_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__10));
v_a_886_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0);
v___x_887_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_886_, v___x_885_, v___x_884_, v___x_883_, v___x_882_, v___x_881_, v___x_880_, v___x_882_);
return v___x_887_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__31(void){
_start:
{
lean_object* v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; 
v___x_888_ = lean_box(0);
v___x_889_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__30, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__30);
v___x_890_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_890_, 0, v___x_889_);
lean_ctor_set(v___x_890_, 1, v___x_888_);
return v___x_890_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__32(void){
_start:
{
lean_object* v___x_891_; lean_object* v___x_892_; lean_object* v___x_893_; 
v___x_891_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__31, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__31);
v___x_892_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__29, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__29_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__29);
v___x_893_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_893_, 0, v___x_892_);
lean_ctor_set(v___x_893_, 1, v___x_891_);
return v___x_893_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__33(void){
_start:
{
lean_object* v___x_894_; lean_object* v___x_895_; lean_object* v___x_896_; 
v___x_894_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__32, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__32_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__32);
v___x_895_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__20, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__20);
v___x_896_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_896_, 0, v___x_895_);
lean_ctor_set(v___x_896_, 1, v___x_894_);
return v___x_896_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__34(void){
_start:
{
lean_object* v___x_897_; lean_object* v___x_898_; lean_object* v___x_899_; 
v___x_897_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__33, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__33);
v___x_898_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__15, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__15_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__15);
v___x_899_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_899_, 0, v___x_898_);
lean_ctor_set(v___x_899_, 1, v___x_897_);
return v___x_899_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__35(void){
_start:
{
lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; 
v___x_900_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__34, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__34);
v___x_901_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__13, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__13);
v___x_902_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_902_, 0, v___x_901_);
lean_ctor_set(v___x_902_, 1, v___x_900_);
return v___x_902_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__36(void){
_start:
{
lean_object* v___x_903_; lean_object* v___x_904_; lean_object* v___x_905_; 
v___x_903_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__35, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__35_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__35);
v___x_904_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__2);
v___x_905_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_905_, 0, v___x_904_);
lean_ctor_set(v___x_905_, 1, v___x_903_);
return v___x_905_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_SlowStream_ops(lean_object* v_start_906_){
_start:
{
lean_object* v___x_907_; lean_object* v_a_908_; lean_object* v___x_909_; lean_object* v___x_910_; lean_object* v___x_911_; lean_object* v___x_912_; lean_object* v___x_913_; lean_object* v___x_914_; lean_object* v___x_915_; 
v___x_907_ = lean_box(0);
v_a_908_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__0);
v___x_909_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__1));
v___x_910_ = lean_unsigned_to_nat(0u);
v___x_911_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_912_ = lp_TensorEngine_TensorEngine_Rules_Ex_width(v_start_906_);
v___x_913_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_908_, v___x_909_, v___x_910_, v___x_907_, v___x_911_, v___x_907_, v___x_912_, v___x_907_);
v___x_914_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__36, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__36_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__36);
v___x_915_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_915_, 0, v___x_913_);
lean_ctor_set(v___x_915_, 1, v___x_914_);
return v___x_915_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8(void){
_start:
{
lean_object* v___x_936_; lean_object* v___x_937_; lean_object* v___x_938_; lean_object* v_a_939_; 
v___x_936_ = lean_box(0);
v___x_937_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__7));
v___x_938_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__4));
v_a_939_ = lp_TensorEngine_TensorEngine_Rules_Ex_assume(v___x_938_, v___x_937_, v___x_936_);
return v_a_939_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__9(void){
_start:
{
lean_object* v___x_940_; lean_object* v___x_941_; lean_object* v___x_942_; lean_object* v___x_943_; lean_object* v_a_944_; lean_object* v___x_945_; 
v___x_940_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_941_ = lean_box(0);
v___x_942_ = lean_unsigned_to_nat(0u);
v___x_943_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__0));
v_a_944_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8);
v___x_945_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_944_, v___x_943_, v___x_942_, v___x_941_, v___x_940_, v___x_941_, v___x_941_, v___x_941_);
return v___x_945_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__10(void){
_start:
{
lean_object* v___x_946_; lean_object* v___x_947_; lean_object* v___x_948_; lean_object* v___x_949_; lean_object* v_a_950_; lean_object* v___x_951_; 
v___x_946_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_947_ = lean_box(0);
v___x_948_ = lean_unsigned_to_nat(0u);
v___x_949_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__2));
v_a_950_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8);
v___x_951_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_950_, v___x_949_, v___x_948_, v___x_947_, v___x_946_, v___x_947_, v___x_947_, v___x_947_);
return v___x_951_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__13(void){
_start:
{
lean_object* v___x_954_; lean_object* v___x_955_; lean_object* v___x_956_; lean_object* v___x_957_; lean_object* v___x_958_; lean_object* v___x_959_; uint8_t v___x_960_; lean_object* v___x_961_; lean_object* v___x_962_; lean_object* v___x_963_; lean_object* v___x_964_; lean_object* v___x_965_; 
v___x_954_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_955_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__3));
v___x_956_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__12));
v___x_957_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_958_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__22, &lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__22);
v___x_959_ = lean_unsigned_to_nat(0u);
v___x_960_ = 0;
v___x_961_ = lean_box(0);
v___x_962_ = lean_box(0);
v___x_963_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__1));
v___x_964_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__11));
v___x_965_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_965_, 0, v___x_964_);
lean_ctor_set(v___x_965_, 1, v___x_963_);
lean_ctor_set(v___x_965_, 2, v___x_962_);
lean_ctor_set(v___x_965_, 3, v___x_961_);
lean_ctor_set(v___x_965_, 4, v___x_961_);
lean_ctor_set(v___x_965_, 5, v___x_962_);
lean_ctor_set(v___x_965_, 6, v___x_962_);
lean_ctor_set(v___x_965_, 7, v___x_962_);
lean_ctor_set(v___x_965_, 8, v___x_962_);
lean_ctor_set(v___x_965_, 9, v___x_963_);
lean_ctor_set(v___x_965_, 10, v___x_962_);
lean_ctor_set(v___x_965_, 11, v___x_962_);
lean_ctor_set(v___x_965_, 12, v___x_962_);
lean_ctor_set(v___x_965_, 13, v___x_962_);
lean_ctor_set(v___x_965_, 14, v___x_962_);
lean_ctor_set(v___x_965_, 15, v___x_962_);
lean_ctor_set(v___x_965_, 16, v___x_962_);
lean_ctor_set(v___x_965_, 17, v___x_962_);
lean_ctor_set(v___x_965_, 18, v___x_962_);
lean_ctor_set(v___x_965_, 19, v___x_962_);
lean_ctor_set(v___x_965_, 20, v___x_962_);
lean_ctor_set(v___x_965_, 21, v___x_962_);
lean_ctor_set(v___x_965_, 22, v___x_962_);
lean_ctor_set(v___x_965_, 23, v___x_959_);
lean_ctor_set(v___x_965_, 24, v___x_962_);
lean_ctor_set(v___x_965_, 25, v___x_958_);
lean_ctor_set(v___x_965_, 26, v___x_957_);
lean_ctor_set(v___x_965_, 27, v___x_956_);
lean_ctor_set(v___x_965_, 28, v___x_955_);
lean_ctor_set(v___x_965_, 29, v___x_961_);
lean_ctor_set(v___x_965_, 30, v___x_962_);
lean_ctor_set(v___x_965_, 31, v___x_962_);
lean_ctor_set(v___x_965_, 32, v___x_962_);
lean_ctor_set(v___x_965_, 33, v___x_962_);
lean_ctor_set(v___x_965_, 34, v___x_954_);
lean_ctor_set(v___x_965_, 35, v___x_962_);
lean_ctor_set(v___x_965_, 36, v___x_962_);
lean_ctor_set_uint8(v___x_965_, sizeof(void*)*37, v___x_960_);
lean_ctor_set_uint8(v___x_965_, sizeof(void*)*37 + 1, v___x_960_);
lean_ctor_set_uint8(v___x_965_, sizeof(void*)*37 + 2, v___x_960_);
lean_ctor_set_uint8(v___x_965_, sizeof(void*)*37 + 3, v___x_960_);
lean_ctor_set_uint8(v___x_965_, sizeof(void*)*37 + 4, v___x_960_);
lean_ctor_set_uint8(v___x_965_, sizeof(void*)*37 + 5, v___x_960_);
lean_ctor_set_uint8(v___x_965_, sizeof(void*)*37 + 6, v___x_960_);
lean_ctor_set_uint8(v___x_965_, sizeof(void*)*37 + 7, v___x_960_);
lean_ctor_set_uint8(v___x_965_, sizeof(void*)*37 + 8, v___x_960_);
return v___x_965_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__16(void){
_start:
{
lean_object* v___x_972_; lean_object* v___x_973_; lean_object* v___x_974_; lean_object* v___x_975_; lean_object* v_a_976_; lean_object* v___x_977_; 
v___x_972_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__4));
v___x_973_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_SlowStream_ops___closed__27));
v___x_974_ = lean_box(0);
v___x_975_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_Ex_linear___closed__5));
v_a_976_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8);
v___x_977_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_977_, 0, v_a_976_);
lean_ctor_set(v___x_977_, 1, v___x_975_);
lean_ctor_set(v___x_977_, 2, v___x_974_);
lean_ctor_set(v___x_977_, 3, v___x_973_);
lean_ctor_set(v___x_977_, 4, v___x_972_);
lean_ctor_set(v___x_977_, 5, v___x_974_);
return v___x_977_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__17(void){
_start:
{
lean_object* v___x_978_; lean_object* v___x_979_; lean_object* v___x_980_; lean_object* v___x_981_; lean_object* v___x_982_; 
v___x_978_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__16, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__16);
v___x_979_ = lean_box(0);
v___x_980_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__15));
v___x_981_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__13, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__13_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__13);
v___x_982_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_982_, 0, v___x_981_);
lean_ctor_set(v___x_982_, 1, v___x_980_);
lean_ctor_set(v___x_982_, 2, v___x_979_);
lean_ctor_set(v___x_982_, 3, v___x_978_);
lean_ctor_set(v___x_982_, 4, v___x_979_);
return v___x_982_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__19(void){
_start:
{
lean_object* v___x_984_; lean_object* v___x_985_; lean_object* v___x_986_; lean_object* v___x_987_; lean_object* v_a_988_; lean_object* v___x_989_; 
v___x_984_ = lean_box(0);
v___x_985_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_986_ = lean_unsigned_to_nat(3u);
v___x_987_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__18));
v_a_988_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8);
v___x_989_ = lp_TensorEngine_TensorEngine_Rules_Ex_normNoGain(v_a_988_, v___x_987_, v___x_986_, v___x_985_, v___x_984_);
return v___x_989_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__20(void){
_start:
{
lean_object* v___x_990_; lean_object* v___x_991_; lean_object* v___x_992_; lean_object* v___x_993_; lean_object* v___x_994_; lean_object* v_a_995_; lean_object* v___x_996_; 
v___x_990_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10, &lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_net___closed__10);
v___x_991_ = lean_box(0);
v___x_992_ = lean_obj_once(&lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1, &lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1_once, _init_lp_TensorEngine_List_mapTR_loop___at___00TensorEngine_Rules_Ex_plain_spec__0___closed__1);
v___x_993_ = lean_unsigned_to_nat(4u);
v___x_994_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_MlpMuon_structures___closed__10));
v_a_995_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__8);
v___x_996_ = lp_TensorEngine_TensorEngine_Rules_Ex_linear(v_a_995_, v___x_994_, v___x_993_, v___x_992_, v___x_991_, v___x_990_, v___x_990_, v___x_991_);
return v___x_996_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__21(void){
_start:
{
lean_object* v___x_997_; lean_object* v___x_998_; lean_object* v___x_999_; 
v___x_997_ = lean_box(0);
v___x_998_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__20, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__20);
v___x_999_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_999_, 0, v___x_998_);
lean_ctor_set(v___x_999_, 1, v___x_997_);
return v___x_999_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__22(void){
_start:
{
lean_object* v___x_1000_; lean_object* v___x_1001_; lean_object* v___x_1002_; 
v___x_1000_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__21, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__21);
v___x_1001_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__19, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__19);
v___x_1002_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1002_, 0, v___x_1001_);
lean_ctor_set(v___x_1002_, 1, v___x_1000_);
return v___x_1002_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__23(void){
_start:
{
lean_object* v___x_1003_; lean_object* v___x_1004_; lean_object* v___x_1005_; 
v___x_1003_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__22, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__22);
v___x_1004_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__17, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__17_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__17);
v___x_1005_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1005_, 0, v___x_1004_);
lean_ctor_set(v___x_1005_, 1, v___x_1003_);
return v___x_1005_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__24(void){
_start:
{
lean_object* v___x_1006_; lean_object* v___x_1007_; lean_object* v___x_1008_; 
v___x_1006_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__23, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__23);
v___x_1007_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__10);
v___x_1008_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1008_, 0, v___x_1007_);
lean_ctor_set(v___x_1008_, 1, v___x_1006_);
return v___x_1008_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__25(void){
_start:
{
lean_object* v___x_1009_; lean_object* v___x_1010_; lean_object* v___x_1011_; 
v___x_1009_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__24, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__24_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__24);
v___x_1010_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__9);
v___x_1011_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1011_, 0, v___x_1010_);
lean_ctor_set(v___x_1011_, 1, v___x_1009_);
return v___x_1011_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops(void){
_start:
{
lean_object* v___x_1012_; 
v___x_1012_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__25, &lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__25_once, _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops___closed__25);
return v___x_1012_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Graph(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_ExamplesMore(uint8_t builtin) {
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
lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops = _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_MlpMuon_ops);
lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank = _init_lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_MlpMuon_opsRank);
lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions = _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Ngpt_assumptions);
lp_TensorEngine_TensorEngine_Rules_Ngpt_ops = _init_lp_TensorEngine_TensorEngine_Rules_Ngpt_ops();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_Ngpt_ops);
lp_TensorEngine_TensorEngine_Rules_CatNorm_ops = _init_lp_TensorEngine_TensorEngine_Rules_CatNorm_ops();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_CatNorm_ops);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
