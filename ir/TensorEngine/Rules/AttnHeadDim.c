// Lean compiler output
// Module: TensorEngine.Rules.AttnHeadDim
// Imports: public import Init public meta import Init public import TensorEngine.Rules.Examples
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
extern lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_assumptions;
lean_object* l_Nat_cast___at___00Dyadic_toRat_spec__0(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_width(lean_object*);
lean_object* l_Rat_neg(lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_linear(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_norm(lean_object*, lean_object*);
lean_object* l_Rat_div(lean_object*, lean_object*);
lean_object* lp_TensorEngine_TensorEngine_Rules_Attn_seq(lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "embed"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__0_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__3;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ln"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__4_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__5;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_q"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__6_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__8_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__8;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__9_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__9;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__12_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__12;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_k"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__13_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__14;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_v"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__16;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "contract"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "-"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__18_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__19;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__20_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__20;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__23;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "scores"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 11, .m_capacity = 11, .m_length = 10, .m_data = "coordinate"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__25_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__27;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(4) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__28_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(3) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__28_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__29_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "shared"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__30 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__30_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__31_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__31;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__32_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__33;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__34;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "softmax"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__35_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__36_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "probs"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__37_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__38;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(6) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__39_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__40;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__41;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__42;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "attend"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__43 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__43_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__44;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "attn"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__45 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__45_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__46_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__46;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(5) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__47 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__47_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(7) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__47_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__48 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__48_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__49;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__50_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__50;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__51;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__52;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "reshape"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__53 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__53_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "merge"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__54 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__54_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__55;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(8) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__56 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__56_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__57;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__58;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__59;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__60;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "W_o"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__61 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__61_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__62;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "add"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__63 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__63_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "res"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__64 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__64_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__65_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__65;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(10) << 1) | 1)),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__66 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__66_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__66_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__67 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__67_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__68_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__68;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__69_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__69;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "ln_f"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__70 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__70_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__71_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__71;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "unembed"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__72 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__72_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__73_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__73;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__74_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__74;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__75_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__75;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__76_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__76;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__77_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__77;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__78_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__78;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__79_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__79;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__80_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__80;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__81_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__81;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__82_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__82;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__83_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__83;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__84_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__84;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__85_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__85;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__86_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__86;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules_AttnHd_ops;
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1(void){
_start:
{
lean_object* v___x_2_; lean_object* v___x_3_; 
v___x_2_ = lean_unsigned_to_nat(1u);
v___x_3_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_2_);
return v___x_3_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1);
v___x_5_ = lp_TensorEngine_TensorEngine_Rules_Attn_width(v___x_4_);
return v___x_5_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__3(void){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; lean_object* v___x_8_; lean_object* v___x_9_; lean_object* v___x_10_; 
v___x_6_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_7_ = lean_box(0);
v___x_8_ = lean_unsigned_to_nat(0u);
v___x_9_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__0));
v___x_10_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_9_, v___x_8_, v___x_7_, v___x_6_, v___x_7_, v___x_7_, v___x_7_);
return v___x_10_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__5(void){
_start:
{
lean_object* v___x_12_; lean_object* v___x_13_; lean_object* v___x_14_; 
v___x_12_ = lean_unsigned_to_nat(1u);
v___x_13_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__4));
v___x_14_ = lp_TensorEngine_TensorEngine_Rules_Attn_norm(v___x_13_, v___x_12_);
return v___x_14_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7(void){
_start:
{
lean_object* v___x_16_; lean_object* v___x_17_; 
v___x_16_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1);
v___x_17_ = l_Rat_neg(v___x_16_);
return v___x_17_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__8(void){
_start:
{
lean_object* v___x_18_; lean_object* v___x_19_; 
v___x_18_ = lean_unsigned_to_nat(2u);
v___x_19_ = l_Nat_cast___at___00Dyadic_toRat_spec__0(v___x_18_);
return v___x_19_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__9(void){
_start:
{
lean_object* v___x_20_; lean_object* v___x_21_; lean_object* v___x_22_; 
v___x_20_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__8, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__8_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__8);
v___x_21_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7);
v___x_22_ = l_Rat_div(v___x_21_, v___x_20_);
return v___x_22_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10(void){
_start:
{
lean_object* v___x_23_; lean_object* v___x_24_; 
v___x_23_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__9);
v___x_24_ = lp_TensorEngine_TensorEngine_Rules_Attn_width(v___x_23_);
return v___x_24_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11(void){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; 
v___x_25_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7);
v___x_26_ = lp_TensorEngine_TensorEngine_Rules_Attn_width(v___x_25_);
return v___x_26_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__12(void){
_start:
{
lean_object* v___x_27_; lean_object* v___x_28_; lean_object* v___x_29_; lean_object* v___x_30_; lean_object* v___x_31_; lean_object* v___x_32_; lean_object* v___x_33_; 
v___x_27_ = lean_box(0);
v___x_28_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11);
v___x_29_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10);
v___x_30_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_31_ = lean_unsigned_to_nat(2u);
v___x_32_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__6));
v___x_33_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_32_, v___x_31_, v___x_30_, v___x_30_, v___x_29_, v___x_28_, v___x_27_);
return v___x_33_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__14(void){
_start:
{
lean_object* v___x_35_; lean_object* v___x_36_; lean_object* v___x_37_; lean_object* v___x_38_; lean_object* v___x_39_; lean_object* v___x_40_; lean_object* v___x_41_; 
v___x_35_ = lean_box(0);
v___x_36_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11);
v___x_37_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10);
v___x_38_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_39_ = lean_unsigned_to_nat(2u);
v___x_40_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__13));
v___x_41_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_40_, v___x_39_, v___x_38_, v___x_38_, v___x_37_, v___x_36_, v___x_35_);
return v___x_41_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__16(void){
_start:
{
lean_object* v___x_43_; lean_object* v___x_44_; lean_object* v___x_45_; lean_object* v___x_46_; lean_object* v___x_47_; lean_object* v___x_48_; lean_object* v___x_49_; 
v___x_43_ = lean_box(0);
v___x_44_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11);
v___x_45_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10);
v___x_46_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_47_ = lean_unsigned_to_nat(2u);
v___x_48_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__15));
v___x_49_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_48_, v___x_47_, v___x_46_, v___x_46_, v___x_45_, v___x_44_, v___x_43_);
return v___x_49_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__19(void){
_start:
{
lean_object* v___x_52_; lean_object* v___x_53_; 
v___x_52_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_53_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_53_, 0, v___x_52_);
return v___x_53_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__20(void){
_start:
{
lean_object* v___x_54_; lean_object* v___x_55_; 
v___x_54_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__1);
v___x_55_ = lp_TensorEngine_TensorEngine_Rules_Attn_seq(v___x_54_);
return v___x_55_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21(void){
_start:
{
lean_object* v___x_56_; lean_object* v___x_57_; 
v___x_56_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__20, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__20_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__20);
v___x_57_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_57_, 0, v___x_56_);
return v___x_57_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22(void){
_start:
{
lean_object* v___x_58_; lean_object* v___x_59_; lean_object* v___x_60_; 
v___x_58_ = lean_box(0);
v___x_59_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_60_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_60_, 0, v___x_59_);
lean_ctor_set(v___x_60_, 1, v___x_58_);
return v___x_60_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__23(void){
_start:
{
lean_object* v___x_61_; lean_object* v___x_62_; lean_object* v___x_63_; 
v___x_61_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22);
v___x_62_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_63_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_63_, 0, v___x_62_);
lean_ctor_set(v___x_63_, 1, v___x_61_);
return v___x_63_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__27(void){
_start:
{
lean_object* v___x_67_; lean_object* v___x_68_; lean_object* v___x_69_; lean_object* v___x_70_; lean_object* v___x_71_; lean_object* v___x_72_; lean_object* v___x_73_; uint8_t v___x_74_; lean_object* v___x_75_; lean_object* v___x_76_; lean_object* v___x_77_; lean_object* v___x_78_; lean_object* v___x_79_; 
v___x_67_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_68_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__25));
v___x_69_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__24));
v___x_70_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__23, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__23);
v___x_71_ = lean_unsigned_to_nat(0u);
v___x_72_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21);
v___x_73_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__19, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__19_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__19);
v___x_74_ = 0;
v___x_75_ = lean_box(0);
v___x_76_ = lean_box(0);
v___x_77_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__18));
v___x_78_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__17));
v___x_79_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_79_, 0, v___x_78_);
lean_ctor_set(v___x_79_, 1, v___x_77_);
lean_ctor_set(v___x_79_, 2, v___x_76_);
lean_ctor_set(v___x_79_, 3, v___x_75_);
lean_ctor_set(v___x_79_, 4, v___x_75_);
lean_ctor_set(v___x_79_, 5, v___x_76_);
lean_ctor_set(v___x_79_, 6, v___x_76_);
lean_ctor_set(v___x_79_, 7, v___x_76_);
lean_ctor_set(v___x_79_, 8, v___x_76_);
lean_ctor_set(v___x_79_, 9, v___x_77_);
lean_ctor_set(v___x_79_, 10, v___x_73_);
lean_ctor_set(v___x_79_, 11, v___x_72_);
lean_ctor_set(v___x_79_, 12, v___x_76_);
lean_ctor_set(v___x_79_, 13, v___x_76_);
lean_ctor_set(v___x_79_, 14, v___x_76_);
lean_ctor_set(v___x_79_, 15, v___x_76_);
lean_ctor_set(v___x_79_, 16, v___x_76_);
lean_ctor_set(v___x_79_, 17, v___x_76_);
lean_ctor_set(v___x_79_, 18, v___x_76_);
lean_ctor_set(v___x_79_, 19, v___x_76_);
lean_ctor_set(v___x_79_, 20, v___x_76_);
lean_ctor_set(v___x_79_, 21, v___x_76_);
lean_ctor_set(v___x_79_, 22, v___x_76_);
lean_ctor_set(v___x_79_, 23, v___x_71_);
lean_ctor_set(v___x_79_, 24, v___x_76_);
lean_ctor_set(v___x_79_, 25, v___x_70_);
lean_ctor_set(v___x_79_, 26, v___x_75_);
lean_ctor_set(v___x_79_, 27, v___x_69_);
lean_ctor_set(v___x_79_, 28, v___x_68_);
lean_ctor_set(v___x_79_, 29, v___x_75_);
lean_ctor_set(v___x_79_, 30, v___x_76_);
lean_ctor_set(v___x_79_, 31, v___x_76_);
lean_ctor_set(v___x_79_, 32, v___x_76_);
lean_ctor_set(v___x_79_, 33, v___x_76_);
lean_ctor_set(v___x_79_, 34, v___x_67_);
lean_ctor_set(v___x_79_, 35, v___x_76_);
lean_ctor_set(v___x_79_, 36, v___x_76_);
lean_ctor_set_uint8(v___x_79_, sizeof(void*)*37, v___x_74_);
lean_ctor_set_uint8(v___x_79_, sizeof(void*)*37 + 1, v___x_74_);
lean_ctor_set_uint8(v___x_79_, sizeof(void*)*37 + 2, v___x_74_);
lean_ctor_set_uint8(v___x_79_, sizeof(void*)*37 + 3, v___x_74_);
lean_ctor_set_uint8(v___x_79_, sizeof(void*)*37 + 4, v___x_74_);
lean_ctor_set_uint8(v___x_79_, sizeof(void*)*37 + 5, v___x_74_);
lean_ctor_set_uint8(v___x_79_, sizeof(void*)*37 + 6, v___x_74_);
lean_ctor_set_uint8(v___x_79_, sizeof(void*)*37 + 7, v___x_74_);
lean_ctor_set_uint8(v___x_79_, sizeof(void*)*37 + 8, v___x_74_);
return v___x_79_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__31(void){
_start:
{
lean_object* v___x_87_; lean_object* v___x_88_; 
v___x_87_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11);
v___x_88_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_88_, 0, v___x_87_);
return v___x_88_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__33(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; lean_object* v___x_93_; lean_object* v___x_94_; lean_object* v___x_95_; lean_object* v___x_96_; lean_object* v___x_97_; 
v___x_91_ = lean_box(0);
v___x_92_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_93_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__32));
v___x_94_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__31, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__31_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__31);
v___x_95_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__30));
v___x_96_ = lp_TensorEngine_TensorEngine_Rules_Attn_assumptions;
v___x_97_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_97_, 0, v___x_96_);
lean_ctor_set(v___x_97_, 1, v___x_95_);
lean_ctor_set(v___x_97_, 2, v___x_94_);
lean_ctor_set(v___x_97_, 3, v___x_93_);
lean_ctor_set(v___x_97_, 4, v___x_92_);
lean_ctor_set(v___x_97_, 5, v___x_91_);
return v___x_97_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__34(void){
_start:
{
lean_object* v___x_98_; lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; lean_object* v___x_102_; 
v___x_98_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__33, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__33_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__33);
v___x_99_ = lean_box(0);
v___x_100_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__29));
v___x_101_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__27, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__27_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__27);
v___x_102_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_102_, 0, v___x_101_);
lean_ctor_set(v___x_102_, 1, v___x_100_);
lean_ctor_set(v___x_102_, 2, v___x_99_);
lean_ctor_set(v___x_102_, 3, v___x_98_);
lean_ctor_set(v___x_102_, 4, v___x_99_);
return v___x_102_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__38(void){
_start:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; uint8_t v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_107_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_108_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__25));
v___x_109_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__37));
v___x_110_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__36));
v___x_111_ = lean_unsigned_to_nat(0u);
v___x_112_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21);
v___x_113_ = 0;
v___x_114_ = lean_box(0);
v___x_115_ = lean_box(0);
v___x_116_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__18));
v___x_117_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__35));
v___x_118_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_118_, 0, v___x_117_);
lean_ctor_set(v___x_118_, 1, v___x_116_);
lean_ctor_set(v___x_118_, 2, v___x_115_);
lean_ctor_set(v___x_118_, 3, v___x_114_);
lean_ctor_set(v___x_118_, 4, v___x_114_);
lean_ctor_set(v___x_118_, 5, v___x_115_);
lean_ctor_set(v___x_118_, 6, v___x_115_);
lean_ctor_set(v___x_118_, 7, v___x_115_);
lean_ctor_set(v___x_118_, 8, v___x_115_);
lean_ctor_set(v___x_118_, 9, v___x_116_);
lean_ctor_set(v___x_118_, 10, v___x_115_);
lean_ctor_set(v___x_118_, 11, v___x_112_);
lean_ctor_set(v___x_118_, 12, v___x_115_);
lean_ctor_set(v___x_118_, 13, v___x_115_);
lean_ctor_set(v___x_118_, 14, v___x_115_);
lean_ctor_set(v___x_118_, 15, v___x_115_);
lean_ctor_set(v___x_118_, 16, v___x_115_);
lean_ctor_set(v___x_118_, 17, v___x_115_);
lean_ctor_set(v___x_118_, 18, v___x_115_);
lean_ctor_set(v___x_118_, 19, v___x_115_);
lean_ctor_set(v___x_118_, 20, v___x_115_);
lean_ctor_set(v___x_118_, 21, v___x_115_);
lean_ctor_set(v___x_118_, 22, v___x_115_);
lean_ctor_set(v___x_118_, 23, v___x_111_);
lean_ctor_set(v___x_118_, 24, v___x_115_);
lean_ctor_set(v___x_118_, 25, v___x_110_);
lean_ctor_set(v___x_118_, 26, v___x_114_);
lean_ctor_set(v___x_118_, 27, v___x_109_);
lean_ctor_set(v___x_118_, 28, v___x_108_);
lean_ctor_set(v___x_118_, 29, v___x_114_);
lean_ctor_set(v___x_118_, 30, v___x_115_);
lean_ctor_set(v___x_118_, 31, v___x_115_);
lean_ctor_set(v___x_118_, 32, v___x_115_);
lean_ctor_set(v___x_118_, 33, v___x_115_);
lean_ctor_set(v___x_118_, 34, v___x_107_);
lean_ctor_set(v___x_118_, 35, v___x_115_);
lean_ctor_set(v___x_118_, 36, v___x_115_);
lean_ctor_set_uint8(v___x_118_, sizeof(void*)*37, v___x_113_);
lean_ctor_set_uint8(v___x_118_, sizeof(void*)*37 + 1, v___x_113_);
lean_ctor_set_uint8(v___x_118_, sizeof(void*)*37 + 2, v___x_113_);
lean_ctor_set_uint8(v___x_118_, sizeof(void*)*37 + 3, v___x_113_);
lean_ctor_set_uint8(v___x_118_, sizeof(void*)*37 + 4, v___x_113_);
lean_ctor_set_uint8(v___x_118_, sizeof(void*)*37 + 5, v___x_113_);
lean_ctor_set_uint8(v___x_118_, sizeof(void*)*37 + 6, v___x_113_);
lean_ctor_set_uint8(v___x_118_, sizeof(void*)*37 + 7, v___x_113_);
lean_ctor_set_uint8(v___x_118_, sizeof(void*)*37 + 8, v___x_113_);
return v___x_118_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__40(void){
_start:
{
lean_object* v___x_122_; lean_object* v___x_123_; 
v___x_122_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10);
v___x_123_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_123_, 0, v___x_122_);
return v___x_123_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__41(void){
_start:
{
lean_object* v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; 
v___x_124_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_125_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__40, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__40_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__40);
v___x_126_ = lean_box(0);
v___x_127_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__30));
v___x_128_ = lp_TensorEngine_TensorEngine_Rules_Attn_assumptions;
v___x_129_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_129_, 0, v___x_128_);
lean_ctor_set(v___x_129_, 1, v___x_127_);
lean_ctor_set(v___x_129_, 2, v___x_126_);
lean_ctor_set(v___x_129_, 3, v___x_125_);
lean_ctor_set(v___x_129_, 4, v___x_124_);
lean_ctor_set(v___x_129_, 5, v___x_126_);
return v___x_129_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__42(void){
_start:
{
lean_object* v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___x_134_; 
v___x_130_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__41, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__41_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__41);
v___x_131_ = lean_box(0);
v___x_132_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__39));
v___x_133_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__38, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__38_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__38);
v___x_134_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_134_, 0, v___x_133_);
lean_ctor_set(v___x_134_, 1, v___x_132_);
lean_ctor_set(v___x_134_, 2, v___x_131_);
lean_ctor_set(v___x_134_, 3, v___x_130_);
lean_ctor_set(v___x_134_, 4, v___x_131_);
return v___x_134_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__44(void){
_start:
{
lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; 
v___x_136_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22);
v___x_137_ = lean_box(0);
v___x_138_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_138_, 0, v___x_137_);
lean_ctor_set(v___x_138_, 1, v___x_136_);
return v___x_138_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__46(void){
_start:
{
lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; uint8_t v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; lean_object* v___x_152_; 
v___x_140_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_141_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__25));
v___x_142_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__45));
v___x_143_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_144_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__44, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__44_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__44);
v___x_145_ = lean_unsigned_to_nat(0u);
v___x_146_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__21);
v___x_147_ = 0;
v___x_148_ = lean_box(0);
v___x_149_ = lean_box(0);
v___x_150_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__18));
v___x_151_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__43));
v___x_152_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_152_, 0, v___x_151_);
lean_ctor_set(v___x_152_, 1, v___x_150_);
lean_ctor_set(v___x_152_, 2, v___x_149_);
lean_ctor_set(v___x_152_, 3, v___x_148_);
lean_ctor_set(v___x_152_, 4, v___x_148_);
lean_ctor_set(v___x_152_, 5, v___x_149_);
lean_ctor_set(v___x_152_, 6, v___x_149_);
lean_ctor_set(v___x_152_, 7, v___x_149_);
lean_ctor_set(v___x_152_, 8, v___x_149_);
lean_ctor_set(v___x_152_, 9, v___x_150_);
lean_ctor_set(v___x_152_, 10, v___x_149_);
lean_ctor_set(v___x_152_, 11, v___x_146_);
lean_ctor_set(v___x_152_, 12, v___x_149_);
lean_ctor_set(v___x_152_, 13, v___x_149_);
lean_ctor_set(v___x_152_, 14, v___x_149_);
lean_ctor_set(v___x_152_, 15, v___x_149_);
lean_ctor_set(v___x_152_, 16, v___x_149_);
lean_ctor_set(v___x_152_, 17, v___x_149_);
lean_ctor_set(v___x_152_, 18, v___x_149_);
lean_ctor_set(v___x_152_, 19, v___x_149_);
lean_ctor_set(v___x_152_, 20, v___x_149_);
lean_ctor_set(v___x_152_, 21, v___x_149_);
lean_ctor_set(v___x_152_, 22, v___x_149_);
lean_ctor_set(v___x_152_, 23, v___x_145_);
lean_ctor_set(v___x_152_, 24, v___x_149_);
lean_ctor_set(v___x_152_, 25, v___x_144_);
lean_ctor_set(v___x_152_, 26, v___x_143_);
lean_ctor_set(v___x_152_, 27, v___x_142_);
lean_ctor_set(v___x_152_, 28, v___x_141_);
lean_ctor_set(v___x_152_, 29, v___x_148_);
lean_ctor_set(v___x_152_, 30, v___x_149_);
lean_ctor_set(v___x_152_, 31, v___x_149_);
lean_ctor_set(v___x_152_, 32, v___x_149_);
lean_ctor_set(v___x_152_, 33, v___x_149_);
lean_ctor_set(v___x_152_, 34, v___x_140_);
lean_ctor_set(v___x_152_, 35, v___x_149_);
lean_ctor_set(v___x_152_, 36, v___x_149_);
lean_ctor_set_uint8(v___x_152_, sizeof(void*)*37, v___x_147_);
lean_ctor_set_uint8(v___x_152_, sizeof(void*)*37 + 1, v___x_147_);
lean_ctor_set_uint8(v___x_152_, sizeof(void*)*37 + 2, v___x_147_);
lean_ctor_set_uint8(v___x_152_, sizeof(void*)*37 + 3, v___x_147_);
lean_ctor_set_uint8(v___x_152_, sizeof(void*)*37 + 4, v___x_147_);
lean_ctor_set_uint8(v___x_152_, sizeof(void*)*37 + 5, v___x_147_);
lean_ctor_set_uint8(v___x_152_, sizeof(void*)*37 + 6, v___x_147_);
lean_ctor_set_uint8(v___x_152_, sizeof(void*)*37 + 7, v___x_147_);
lean_ctor_set_uint8(v___x_152_, sizeof(void*)*37 + 8, v___x_147_);
return v___x_152_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__49(void){
_start:
{
lean_object* v___x_159_; lean_object* v___x_160_; 
v___x_159_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__7);
v___x_160_ = lp_TensorEngine_TensorEngine_Rules_Attn_seq(v___x_159_);
return v___x_160_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__50(void){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; 
v___x_161_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__49, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__49_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__49);
v___x_162_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_162_, 0, v___x_161_);
return v___x_162_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__51(void){
_start:
{
lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; 
v___x_163_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_164_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__50, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__50_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__50);
v___x_165_ = lean_box(0);
v___x_166_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__30));
v___x_167_ = lp_TensorEngine_TensorEngine_Rules_Attn_assumptions;
v___x_168_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_168_, 0, v___x_167_);
lean_ctor_set(v___x_168_, 1, v___x_166_);
lean_ctor_set(v___x_168_, 2, v___x_165_);
lean_ctor_set(v___x_168_, 3, v___x_164_);
lean_ctor_set(v___x_168_, 4, v___x_163_);
lean_ctor_set(v___x_168_, 5, v___x_165_);
return v___x_168_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__52(void){
_start:
{
lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___x_173_; 
v___x_169_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__51, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__51_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__51);
v___x_170_ = lean_box(0);
v___x_171_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__48));
v___x_172_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__46, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__46_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__46);
v___x_173_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_173_, 0, v___x_172_);
lean_ctor_set(v___x_173_, 1, v___x_171_);
lean_ctor_set(v___x_173_, 2, v___x_170_);
lean_ctor_set(v___x_173_, 3, v___x_169_);
lean_ctor_set(v___x_173_, 4, v___x_170_);
return v___x_173_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__55(void){
_start:
{
lean_object* v___x_176_; lean_object* v___x_177_; lean_object* v___x_178_; lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; uint8_t v___x_182_; lean_object* v___x_183_; lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; 
v___x_176_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_177_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__25));
v___x_178_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__54));
v___x_179_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_180_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__22);
v___x_181_ = lean_unsigned_to_nat(0u);
v___x_182_ = 0;
v___x_183_ = lean_box(0);
v___x_184_ = lean_box(0);
v___x_185_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__18));
v___x_186_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__53));
v___x_187_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_187_, 0, v___x_186_);
lean_ctor_set(v___x_187_, 1, v___x_185_);
lean_ctor_set(v___x_187_, 2, v___x_184_);
lean_ctor_set(v___x_187_, 3, v___x_183_);
lean_ctor_set(v___x_187_, 4, v___x_183_);
lean_ctor_set(v___x_187_, 5, v___x_184_);
lean_ctor_set(v___x_187_, 6, v___x_184_);
lean_ctor_set(v___x_187_, 7, v___x_184_);
lean_ctor_set(v___x_187_, 8, v___x_184_);
lean_ctor_set(v___x_187_, 9, v___x_185_);
lean_ctor_set(v___x_187_, 10, v___x_184_);
lean_ctor_set(v___x_187_, 11, v___x_184_);
lean_ctor_set(v___x_187_, 12, v___x_184_);
lean_ctor_set(v___x_187_, 13, v___x_184_);
lean_ctor_set(v___x_187_, 14, v___x_184_);
lean_ctor_set(v___x_187_, 15, v___x_184_);
lean_ctor_set(v___x_187_, 16, v___x_184_);
lean_ctor_set(v___x_187_, 17, v___x_184_);
lean_ctor_set(v___x_187_, 18, v___x_184_);
lean_ctor_set(v___x_187_, 19, v___x_184_);
lean_ctor_set(v___x_187_, 20, v___x_184_);
lean_ctor_set(v___x_187_, 21, v___x_184_);
lean_ctor_set(v___x_187_, 22, v___x_184_);
lean_ctor_set(v___x_187_, 23, v___x_181_);
lean_ctor_set(v___x_187_, 24, v___x_184_);
lean_ctor_set(v___x_187_, 25, v___x_180_);
lean_ctor_set(v___x_187_, 26, v___x_179_);
lean_ctor_set(v___x_187_, 27, v___x_178_);
lean_ctor_set(v___x_187_, 28, v___x_177_);
lean_ctor_set(v___x_187_, 29, v___x_183_);
lean_ctor_set(v___x_187_, 30, v___x_184_);
lean_ctor_set(v___x_187_, 31, v___x_184_);
lean_ctor_set(v___x_187_, 32, v___x_184_);
lean_ctor_set(v___x_187_, 33, v___x_184_);
lean_ctor_set(v___x_187_, 34, v___x_176_);
lean_ctor_set(v___x_187_, 35, v___x_184_);
lean_ctor_set(v___x_187_, 36, v___x_184_);
lean_ctor_set_uint8(v___x_187_, sizeof(void*)*37, v___x_182_);
lean_ctor_set_uint8(v___x_187_, sizeof(void*)*37 + 1, v___x_182_);
lean_ctor_set_uint8(v___x_187_, sizeof(void*)*37 + 2, v___x_182_);
lean_ctor_set_uint8(v___x_187_, sizeof(void*)*37 + 3, v___x_182_);
lean_ctor_set_uint8(v___x_187_, sizeof(void*)*37 + 4, v___x_182_);
lean_ctor_set_uint8(v___x_187_, sizeof(void*)*37 + 5, v___x_182_);
lean_ctor_set_uint8(v___x_187_, sizeof(void*)*37 + 6, v___x_182_);
lean_ctor_set_uint8(v___x_187_, sizeof(void*)*37 + 7, v___x_182_);
lean_ctor_set_uint8(v___x_187_, sizeof(void*)*37 + 8, v___x_182_);
return v___x_187_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__57(void){
_start:
{
lean_object* v___x_191_; lean_object* v___x_192_; 
v___x_191_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__9, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__9_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__9);
v___x_192_ = lp_TensorEngine_TensorEngine_Rules_Attn_seq(v___x_191_);
return v___x_192_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__58(void){
_start:
{
lean_object* v___x_193_; lean_object* v___x_194_; 
v___x_193_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__57, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__57_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__57);
v___x_194_ = lean_alloc_ctor(1, 1, 0);
lean_ctor_set(v___x_194_, 0, v___x_193_);
return v___x_194_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__59(void){
_start:
{
lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; 
v___x_195_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_196_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__58, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__58_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__58);
v___x_197_ = lean_box(0);
v___x_198_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__30));
v___x_199_ = lp_TensorEngine_TensorEngine_Rules_Attn_assumptions;
v___x_200_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_200_, 0, v___x_199_);
lean_ctor_set(v___x_200_, 1, v___x_198_);
lean_ctor_set(v___x_200_, 2, v___x_197_);
lean_ctor_set(v___x_200_, 3, v___x_196_);
lean_ctor_set(v___x_200_, 4, v___x_195_);
lean_ctor_set(v___x_200_, 5, v___x_197_);
return v___x_200_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__60(void){
_start:
{
lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___x_203_; lean_object* v___x_204_; lean_object* v___x_205_; 
v___x_201_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__59, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__59_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__59);
v___x_202_ = lean_box(0);
v___x_203_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__56));
v___x_204_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__55, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__55_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__55);
v___x_205_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_205_, 0, v___x_204_);
lean_ctor_set(v___x_205_, 1, v___x_203_);
lean_ctor_set(v___x_205_, 2, v___x_202_);
lean_ctor_set(v___x_205_, 3, v___x_201_);
lean_ctor_set(v___x_205_, 4, v___x_202_);
return v___x_205_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__62(void){
_start:
{
lean_object* v___x_207_; lean_object* v___x_208_; lean_object* v___x_209_; lean_object* v___x_210_; lean_object* v___x_211_; lean_object* v___x_212_; lean_object* v___x_213_; 
v___x_207_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__57, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__57_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__57);
v___x_208_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11);
v___x_209_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__10);
v___x_210_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_211_ = lean_unsigned_to_nat(9u);
v___x_212_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__61));
v___x_213_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_212_, v___x_211_, v___x_210_, v___x_210_, v___x_209_, v___x_208_, v___x_207_);
return v___x_213_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__65(void){
_start:
{
lean_object* v___x_216_; lean_object* v___x_217_; lean_object* v___x_218_; lean_object* v___x_219_; lean_object* v___x_220_; lean_object* v___x_221_; uint8_t v___x_222_; lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_227_; 
v___x_216_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_217_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__25));
v___x_218_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__64));
v___x_219_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_220_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__23, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__23);
v___x_221_ = lean_unsigned_to_nat(0u);
v___x_222_ = 0;
v___x_223_ = lean_box(0);
v___x_224_ = lean_box(0);
v___x_225_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__18));
v___x_226_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__63));
v___x_227_ = lean_alloc_ctor(0, 37, 9);
lean_ctor_set(v___x_227_, 0, v___x_226_);
lean_ctor_set(v___x_227_, 1, v___x_225_);
lean_ctor_set(v___x_227_, 2, v___x_224_);
lean_ctor_set(v___x_227_, 3, v___x_223_);
lean_ctor_set(v___x_227_, 4, v___x_223_);
lean_ctor_set(v___x_227_, 5, v___x_224_);
lean_ctor_set(v___x_227_, 6, v___x_224_);
lean_ctor_set(v___x_227_, 7, v___x_224_);
lean_ctor_set(v___x_227_, 8, v___x_224_);
lean_ctor_set(v___x_227_, 9, v___x_225_);
lean_ctor_set(v___x_227_, 10, v___x_224_);
lean_ctor_set(v___x_227_, 11, v___x_224_);
lean_ctor_set(v___x_227_, 12, v___x_224_);
lean_ctor_set(v___x_227_, 13, v___x_224_);
lean_ctor_set(v___x_227_, 14, v___x_224_);
lean_ctor_set(v___x_227_, 15, v___x_224_);
lean_ctor_set(v___x_227_, 16, v___x_224_);
lean_ctor_set(v___x_227_, 17, v___x_224_);
lean_ctor_set(v___x_227_, 18, v___x_224_);
lean_ctor_set(v___x_227_, 19, v___x_224_);
lean_ctor_set(v___x_227_, 20, v___x_224_);
lean_ctor_set(v___x_227_, 21, v___x_224_);
lean_ctor_set(v___x_227_, 22, v___x_224_);
lean_ctor_set(v___x_227_, 23, v___x_221_);
lean_ctor_set(v___x_227_, 24, v___x_224_);
lean_ctor_set(v___x_227_, 25, v___x_220_);
lean_ctor_set(v___x_227_, 26, v___x_219_);
lean_ctor_set(v___x_227_, 27, v___x_218_);
lean_ctor_set(v___x_227_, 28, v___x_217_);
lean_ctor_set(v___x_227_, 29, v___x_223_);
lean_ctor_set(v___x_227_, 30, v___x_224_);
lean_ctor_set(v___x_227_, 31, v___x_224_);
lean_ctor_set(v___x_227_, 32, v___x_224_);
lean_ctor_set(v___x_227_, 33, v___x_224_);
lean_ctor_set(v___x_227_, 34, v___x_216_);
lean_ctor_set(v___x_227_, 35, v___x_224_);
lean_ctor_set(v___x_227_, 36, v___x_224_);
lean_ctor_set_uint8(v___x_227_, sizeof(void*)*37, v___x_222_);
lean_ctor_set_uint8(v___x_227_, sizeof(void*)*37 + 1, v___x_222_);
lean_ctor_set_uint8(v___x_227_, sizeof(void*)*37 + 2, v___x_222_);
lean_ctor_set_uint8(v___x_227_, sizeof(void*)*37 + 3, v___x_222_);
lean_ctor_set_uint8(v___x_227_, sizeof(void*)*37 + 4, v___x_222_);
lean_ctor_set_uint8(v___x_227_, sizeof(void*)*37 + 5, v___x_222_);
lean_ctor_set_uint8(v___x_227_, sizeof(void*)*37 + 6, v___x_222_);
lean_ctor_set_uint8(v___x_227_, sizeof(void*)*37 + 7, v___x_222_);
lean_ctor_set_uint8(v___x_227_, sizeof(void*)*37 + 8, v___x_222_);
return v___x_227_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__68(void){
_start:
{
lean_object* v___x_234_; lean_object* v___x_235_; lean_object* v___x_236_; lean_object* v___x_237_; lean_object* v___x_238_; lean_object* v___x_239_; 
v___x_234_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__26));
v___x_235_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__32));
v___x_236_ = lean_box(0);
v___x_237_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__30));
v___x_238_ = lp_TensorEngine_TensorEngine_Rules_Attn_assumptions;
v___x_239_ = lean_alloc_ctor(0, 6, 0);
lean_ctor_set(v___x_239_, 0, v___x_238_);
lean_ctor_set(v___x_239_, 1, v___x_237_);
lean_ctor_set(v___x_239_, 2, v___x_236_);
lean_ctor_set(v___x_239_, 3, v___x_235_);
lean_ctor_set(v___x_239_, 4, v___x_234_);
lean_ctor_set(v___x_239_, 5, v___x_236_);
return v___x_239_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__69(void){
_start:
{
lean_object* v___x_240_; lean_object* v___x_241_; lean_object* v___x_242_; lean_object* v___x_243_; lean_object* v___x_244_; 
v___x_240_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__68, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__68_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__68);
v___x_241_ = lean_box(0);
v___x_242_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__67));
v___x_243_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__65, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__65_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__65);
v___x_244_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_244_, 0, v___x_243_);
lean_ctor_set(v___x_244_, 1, v___x_242_);
lean_ctor_set(v___x_244_, 2, v___x_241_);
lean_ctor_set(v___x_244_, 3, v___x_240_);
lean_ctor_set(v___x_244_, 4, v___x_241_);
return v___x_244_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__71(void){
_start:
{
lean_object* v___x_246_; lean_object* v___x_247_; lean_object* v___x_248_; 
v___x_246_ = lean_unsigned_to_nat(11u);
v___x_247_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__70));
v___x_248_ = lp_TensorEngine_TensorEngine_Rules_Attn_norm(v___x_247_, v___x_246_);
return v___x_248_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__73(void){
_start:
{
lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; lean_object* v___x_255_; 
v___x_250_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__11);
v___x_251_ = lean_box(0);
v___x_252_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__2);
v___x_253_ = lean_unsigned_to_nat(12u);
v___x_254_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__72));
v___x_255_ = lp_TensorEngine_TensorEngine_Rules_Attn_linear(v___x_254_, v___x_253_, v___x_252_, v___x_251_, v___x_250_, v___x_250_, v___x_251_);
return v___x_255_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__74(void){
_start:
{
lean_object* v___x_256_; lean_object* v___x_257_; lean_object* v___x_258_; 
v___x_256_ = lean_box(0);
v___x_257_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__73, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__73_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__73);
v___x_258_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_258_, 0, v___x_257_);
lean_ctor_set(v___x_258_, 1, v___x_256_);
return v___x_258_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__75(void){
_start:
{
lean_object* v___x_259_; lean_object* v___x_260_; lean_object* v___x_261_; 
v___x_259_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__74, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__74_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__74);
v___x_260_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__71, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__71_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__71);
v___x_261_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_261_, 0, v___x_260_);
lean_ctor_set(v___x_261_, 1, v___x_259_);
return v___x_261_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__76(void){
_start:
{
lean_object* v___x_262_; lean_object* v___x_263_; lean_object* v___x_264_; 
v___x_262_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__75, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__75_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__75);
v___x_263_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__69, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__69_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__69);
v___x_264_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_264_, 0, v___x_263_);
lean_ctor_set(v___x_264_, 1, v___x_262_);
return v___x_264_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__77(void){
_start:
{
lean_object* v___x_265_; lean_object* v___x_266_; lean_object* v___x_267_; 
v___x_265_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__76, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__76_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__76);
v___x_266_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__62, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__62_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__62);
v___x_267_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_267_, 0, v___x_266_);
lean_ctor_set(v___x_267_, 1, v___x_265_);
return v___x_267_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__78(void){
_start:
{
lean_object* v___x_268_; lean_object* v___x_269_; lean_object* v___x_270_; 
v___x_268_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__77, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__77_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__77);
v___x_269_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__60, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__60_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__60);
v___x_270_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_270_, 0, v___x_269_);
lean_ctor_set(v___x_270_, 1, v___x_268_);
return v___x_270_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__79(void){
_start:
{
lean_object* v___x_271_; lean_object* v___x_272_; lean_object* v___x_273_; 
v___x_271_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__78, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__78_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__78);
v___x_272_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__52, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__52_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__52);
v___x_273_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_273_, 0, v___x_272_);
lean_ctor_set(v___x_273_, 1, v___x_271_);
return v___x_273_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__80(void){
_start:
{
lean_object* v___x_274_; lean_object* v___x_275_; lean_object* v___x_276_; 
v___x_274_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__79, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__79_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__79);
v___x_275_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__42, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__42_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__42);
v___x_276_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_276_, 0, v___x_275_);
lean_ctor_set(v___x_276_, 1, v___x_274_);
return v___x_276_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__81(void){
_start:
{
lean_object* v___x_277_; lean_object* v___x_278_; lean_object* v___x_279_; 
v___x_277_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__80, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__80_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__80);
v___x_278_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__34, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__34_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__34);
v___x_279_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_279_, 0, v___x_278_);
lean_ctor_set(v___x_279_, 1, v___x_277_);
return v___x_279_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__82(void){
_start:
{
lean_object* v___x_280_; lean_object* v___x_281_; lean_object* v___x_282_; 
v___x_280_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__81, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__81_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__81);
v___x_281_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__16, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__16);
v___x_282_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_282_, 0, v___x_281_);
lean_ctor_set(v___x_282_, 1, v___x_280_);
return v___x_282_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__83(void){
_start:
{
lean_object* v___x_283_; lean_object* v___x_284_; lean_object* v___x_285_; 
v___x_283_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__82, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__82_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__82);
v___x_284_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__14, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__14_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__14);
v___x_285_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_285_, 0, v___x_284_);
lean_ctor_set(v___x_285_, 1, v___x_283_);
return v___x_285_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__84(void){
_start:
{
lean_object* v___x_286_; lean_object* v___x_287_; lean_object* v___x_288_; 
v___x_286_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__83, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__83_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__83);
v___x_287_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__12, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__12_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__12);
v___x_288_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_288_, 0, v___x_287_);
lean_ctor_set(v___x_288_, 1, v___x_286_);
return v___x_288_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__85(void){
_start:
{
lean_object* v___x_289_; lean_object* v___x_290_; lean_object* v___x_291_; 
v___x_289_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__84, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__84_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__84);
v___x_290_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__5, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__5_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__5);
v___x_291_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_291_, 0, v___x_290_);
lean_ctor_set(v___x_291_, 1, v___x_289_);
return v___x_291_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__86(void){
_start:
{
lean_object* v___x_292_; lean_object* v___x_293_; lean_object* v___x_294_; 
v___x_292_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__85, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__85_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__85);
v___x_293_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__3, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__3_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__3);
v___x_294_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_294_, 0, v___x_293_);
lean_ctor_set(v___x_294_, 1, v___x_292_);
return v___x_294_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops(void){
_start:
{
lean_object* v___x_295_; 
v___x_295_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__86, &lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__86_once, _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops___closed__86);
return v___x_295_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Examples(uint8_t builtin);
void lean_initialize_runtime_module();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Rules_AttnHeadDim(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Rules_Examples(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_TensorEngine_TensorEngine_Rules_AttnHd_ops = _init_lp_TensorEngine_TensorEngine_Rules_AttnHd_ops();
lean_mark_persistent(lp_TensorEngine_TensorEngine_Rules_AttnHd_ops);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
