// Lean compiler output
// Module: TensorEngine.Proofs.NormLimit.Prog2
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.NormLimit.Prog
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
lean_object* l_Lean_Name_str___override(lean_object*, lean_object*);
lean_object* l_Lean_Name_num___override(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node8(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesNull(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesIdent(lean_object*, lean_object*);
lean_object* l_Lean_replaceRef(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "NormLimit"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value),LEAN_SCALAR_PTR_LITERAL(141, 249, 203, 249, 213, 132, 207, 252)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "Prog2"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value),LEAN_SCALAR_PTR_LITERAL(142, 213, 43, 120, 83, 93, 128, 63)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(183, 142, 100, 92, 189, 69, 152, 247)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__10_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(204, 140, 62, 156, 162, 79, 215, 32)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__12_value),LEAN_SCALAR_PTR_LITERAL(75, 90, 174, 23, 7, 239, 223, 10)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__13_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "NormNet"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__14_value),LEAN_SCALAR_PTR_LITERAL(71, 5, 227, 174, 57, 213, 250, 220)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__15_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termRw"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__16_value),LEAN_SCALAR_PTR_LITERAL(114, 254, 111, 200, 18, 122, 148, 177)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Rw"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__18_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__17_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__19_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__20_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__20_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "RwN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__5_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__6;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(57, 69, 54, 179, 12, 135, 22, 72)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__14_value),LEAN_SCALAR_PTR_LITERAL(203, 16, 55, 144, 160, 53, 72, 161)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(201, 105, 252, 184, 18, 127, 250, 142)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "act"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__13_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__14;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(124, 78, 98, 246, 138, 195, 132, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(124, 78, 98, 246, 138, 195, 132, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "_@"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(117, 148, 74, 90, 234, 131, 169, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(182, 216, 52, 31, 135, 50, 234, 216)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__19_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value),LEAN_SCALAR_PTR_LITERAL(81, 161, 148, 179, 210, 48, 146, 13)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__20_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value),LEAN_SCALAR_PTR_LITERAL(183, 194, 71, 174, 53, 116, 187, 123)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__21_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value),LEAN_SCALAR_PTR_LITERAL(92, 193, 13, 148, 22, 147, 224, 199)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__22_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__23;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "_hygCtx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__25;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "_hyg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__27;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__28;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__29;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__30;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "dact"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__31_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__32;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__31_value),LEAN_SCALAR_PTR_LITERAL(191, 220, 109, 17, 224, 235, 183, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__33_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__31_value),LEAN_SCALAR_PTR_LITERAL(191, 220, 109, 17, 224, 235, 183, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__34_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(74, 137, 230, 183, 144, 206, 65, 93)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__35_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(117, 206, 247, 83, 204, 166, 7, 126)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__36_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value),LEAN_SCALAR_PTR_LITERAL(38, 41, 11, 6, 151, 177, 144, 108)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__37_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value),LEAN_SCALAR_PTR_LITERAL(220, 210, 241, 114, 58, 115, 222, 151)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__38_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__38_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value),LEAN_SCALAR_PTR_LITERAL(147, 73, 9, 54, 108, 214, 64, 240)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__39_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__40;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__41;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__42;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__43_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__43;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__44;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__45_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__45;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "dl"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__46_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__47;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(51, 69, 94, 51, 60, 38, 191, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(51, 69, 94, 51, 60, 38, 191, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__49 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__49_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(198, 244, 12, 141, 254, 92, 7, 88)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__50_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__50_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(241, 178, 133, 170, 206, 162, 209, 27)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__51_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__51_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value),LEAN_SCALAR_PTR_LITERAL(82, 49, 55, 253, 195, 140, 14, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__52 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__52_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__52_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value),LEAN_SCALAR_PTR_LITERAL(248, 213, 1, 174, 27, 59, 119, 107)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__53_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value),LEAN_SCALAR_PTR_LITERAL(223, 64, 197, 6, 85, 210, 3, 9)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__54_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__55;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__56;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__57;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__58;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__59;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__60;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "s"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__61 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__61_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__62_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__62;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__61_value),LEAN_SCALAR_PTR_LITERAL(203, 235, 49, 11, 232, 138, 137, 74)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__63_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__61_value),LEAN_SCALAR_PTR_LITERAL(203, 235, 49, 11, 232, 138, 137, 74)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__64 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__64_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__64_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(142, 140, 34, 115, 116, 115, 217, 196)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__65 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__65_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__65_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(9, 153, 10, 56, 7, 120, 39, 242)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__66 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__66_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__66_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value),LEAN_SCALAR_PTR_LITERAL(90, 68, 140, 160, 230, 186, 247, 115)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__67 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__67_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__67_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value),LEAN_SCALAR_PTR_LITERAL(80, 194, 226, 121, 38, 93, 163, 47)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__68 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__68_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__68_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value),LEAN_SCALAR_PTR_LITERAL(103, 117, 134, 206, 149, 30, 4, 119)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__69 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__69_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__70_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__70;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__71_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__71;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__72_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__72;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__73_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__73;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__74_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__74;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__75_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__75;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "η"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__76 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__76_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__77_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__77;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__76_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__78 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__76_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__79 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__79_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__79_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(192, 17, 190, 173, 88, 190, 17, 35)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__80 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__80_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__80_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(199, 64, 135, 92, 12, 140, 110, 247)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__81 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__81_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__81_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value),LEAN_SCALAR_PTR_LITERAL(108, 150, 5, 87, 17, 16, 170, 67)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__82 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__82_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__82_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value),LEAN_SCALAR_PTR_LITERAL(30, 143, 81, 176, 24, 89, 4, 188)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__83 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__83_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__83_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value),LEAN_SCALAR_PTR_LITERAL(41, 58, 0, 133, 57, 122, 202, 15)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__84 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__84_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__85_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__85;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__86_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__86;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__87_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__87;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__88_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__88;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__89_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__89;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__90_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__90;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "γ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__91 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__91_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__92_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__92;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__91_value),LEAN_SCALAR_PTR_LITERAL(87, 187, 15, 74, 86, 164, 229, 138)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__93 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__93_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__94_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__91_value),LEAN_SCALAR_PTR_LITERAL(87, 187, 15, 74, 86, 164, 229, 138)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__94 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__94_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__95_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__94_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(18, 95, 227, 87, 216, 137, 104, 144)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__95 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__95_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__96_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__95_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(45, 189, 154, 245, 98, 126, 144, 52)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__96 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__96_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__97_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__96_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value),LEAN_SCALAR_PTR_LITERAL(14, 172, 159, 15, 78, 208, 20, 152)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__97 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__97_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__98_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__97_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value),LEAN_SCALAR_PTR_LITERAL(148, 188, 91, 198, 44, 117, 186, 12)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__98 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__98_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__99_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__98_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value),LEAN_SCALAR_PTR_LITERAL(123, 201, 115, 20, 104, 79, 26, 107)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__99 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__99_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__100_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__100;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__101_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__101;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__102_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__102;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__103_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__103;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__104_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__104;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__105_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__105;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__106_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "T"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__106 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__106_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__107_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__107;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__108_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__106_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__108 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__108_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__109_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__106_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__109 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__109_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__110_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__109_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(162, 71, 28, 251, 248, 83, 241, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__110 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__110_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__111_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__110_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(189, 99, 143, 131, 138, 134, 223, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__111 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__111_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__112_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__111_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value),LEAN_SCALAR_PTR_LITERAL(62, 235, 252, 79, 114, 232, 46, 200)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__112 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__112_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__113_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__112_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value),LEAN_SCALAR_PTR_LITERAL(132, 9, 127, 76, 230, 78, 79, 128)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__113 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__113_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__114_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__113_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value),LEAN_SCALAR_PTR_LITERAL(203, 187, 215, 199, 212, 77, 175, 208)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__114 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__114_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__115_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__115;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__116_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__116;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__117_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__117;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__118_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__118;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__119_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__119;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__120_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__120;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__121_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Ws"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__121 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__121_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__122_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__122;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__123_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__121_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__123 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__123_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__124_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__121_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__124 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__124_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__125_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__124_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(42, 162, 67, 86, 101, 208, 39, 109)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__125 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__125_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__126_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__125_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(149, 195, 174, 153, 170, 178, 181, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__126 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__126_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__127_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__126_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__4_value),LEAN_SCALAR_PTR_LITERAL(134, 74, 193, 79, 195, 154, 222, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__127 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__127_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__128_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__127_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__6_value),LEAN_SCALAR_PTR_LITERAL(188, 201, 170, 236, 113, 126, 49, 170)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__128 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__128_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__129_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__128_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__8_value),LEAN_SCALAR_PTR_LITERAL(115, 72, 243, 164, 86, 53, 167, 249)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__129 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__129_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__130_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__130;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__131_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__131;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__132_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__132;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__133_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__133;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__134_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__134;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__135_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__135;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termMo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__0_value),LEAN_SCALAR_PTR_LITERAL(255, 244, 229, 205, 33, 148, 252, 199)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Mo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "MoN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(126, 200, 238, 153, 3, 195, 101, 169)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__14_value),LEAN_SCALAR_PTR_LITERAL(203, 16, 55, 144, 160, 53, 72, 161)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(174, 211, 193, 68, 102, 57, 2, 14)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__MoN__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__MoN__1___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__6(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_57_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__5));
v___x_58_ = l_String_toRawSubstring_x27(v___x_57_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__14(void){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; 
v___x_76_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__13));
v___x_77_ = l_String_toRawSubstring_x27(v___x_76_);
return v___x_77_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__23(void){
_start:
{
lean_object* v___x_99_; lean_object* v___x_100_; lean_object* v___x_101_; 
v___x_99_ = lean_unsigned_to_nat(3055662861u);
v___x_100_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__22));
v___x_101_ = l_Lean_Name_num___override(v___x_100_, v___x_99_);
return v___x_101_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__25(void){
_start:
{
lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; 
v___x_103_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24));
v___x_104_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__23, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__23_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__23);
v___x_105_ = l_Lean_Name_str___override(v___x_104_, v___x_103_);
return v___x_105_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__27(void){
_start:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_107_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26));
v___x_108_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__25, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__25_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__25);
v___x_109_ = l_Lean_Name_str___override(v___x_108_, v___x_107_);
return v___x_109_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__28(void){
_start:
{
lean_object* v___x_110_; lean_object* v___x_111_; lean_object* v___x_112_; 
v___x_110_ = lean_unsigned_to_nat(57u);
v___x_111_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__27, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__27_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__27);
v___x_112_ = l_Lean_Name_num___override(v___x_111_, v___x_110_);
return v___x_112_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__29(void){
_start:
{
lean_object* v___x_113_; lean_object* v___x_114_; lean_object* v___x_115_; 
v___x_113_ = lean_box(0);
v___x_114_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__28, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__28_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__28);
v___x_115_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_115_, 0, v___x_114_);
lean_ctor_set(v___x_115_, 1, v___x_113_);
return v___x_115_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__30(void){
_start:
{
lean_object* v___x_116_; lean_object* v___x_117_; lean_object* v___x_118_; 
v___x_116_ = lean_box(0);
v___x_117_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__29, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__29_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__29);
v___x_118_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_118_, 0, v___x_117_);
lean_ctor_set(v___x_118_, 1, v___x_116_);
return v___x_118_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__32(void){
_start:
{
lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_120_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__31));
v___x_121_ = l_String_toRawSubstring_x27(v___x_120_);
return v___x_121_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__40(void){
_start:
{
lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; 
v___x_142_ = lean_unsigned_to_nat(3055662861u);
v___x_143_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__39));
v___x_144_ = l_Lean_Name_num___override(v___x_143_, v___x_142_);
return v___x_144_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__41(void){
_start:
{
lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; 
v___x_145_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24));
v___x_146_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__40, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__40_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__40);
v___x_147_ = l_Lean_Name_str___override(v___x_146_, v___x_145_);
return v___x_147_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__42(void){
_start:
{
lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___x_150_; 
v___x_148_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26));
v___x_149_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__41, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__41_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__41);
v___x_150_ = l_Lean_Name_str___override(v___x_149_, v___x_148_);
return v___x_150_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__43(void){
_start:
{
lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; 
v___x_151_ = lean_unsigned_to_nat(58u);
v___x_152_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__42, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__42_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__42);
v___x_153_ = l_Lean_Name_num___override(v___x_152_, v___x_151_);
return v___x_153_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__44(void){
_start:
{
lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; 
v___x_154_ = lean_box(0);
v___x_155_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__43, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__43_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__43);
v___x_156_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_156_, 0, v___x_155_);
lean_ctor_set(v___x_156_, 1, v___x_154_);
return v___x_156_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__45(void){
_start:
{
lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; 
v___x_157_ = lean_box(0);
v___x_158_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__44, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__44_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__44);
v___x_159_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_159_, 0, v___x_158_);
lean_ctor_set(v___x_159_, 1, v___x_157_);
return v___x_159_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__47(void){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; 
v___x_161_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__46));
v___x_162_ = l_String_toRawSubstring_x27(v___x_161_);
return v___x_162_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__55(void){
_start:
{
lean_object* v___x_183_; lean_object* v___x_184_; lean_object* v___x_185_; 
v___x_183_ = lean_unsigned_to_nat(3055662861u);
v___x_184_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__54));
v___x_185_ = l_Lean_Name_num___override(v___x_184_, v___x_183_);
return v___x_185_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__56(void){
_start:
{
lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; 
v___x_186_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24));
v___x_187_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__55, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__55_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__55);
v___x_188_ = l_Lean_Name_str___override(v___x_187_, v___x_186_);
return v___x_188_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__57(void){
_start:
{
lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; 
v___x_189_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26));
v___x_190_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__56, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__56_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__56);
v___x_191_ = l_Lean_Name_str___override(v___x_190_, v___x_189_);
return v___x_191_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__58(void){
_start:
{
lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; 
v___x_192_ = lean_unsigned_to_nat(59u);
v___x_193_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__57, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__57_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__57);
v___x_194_ = l_Lean_Name_num___override(v___x_193_, v___x_192_);
return v___x_194_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__59(void){
_start:
{
lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; 
v___x_195_ = lean_box(0);
v___x_196_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__58, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__58_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__58);
v___x_197_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_197_, 0, v___x_196_);
lean_ctor_set(v___x_197_, 1, v___x_195_);
return v___x_197_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__60(void){
_start:
{
lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; 
v___x_198_ = lean_box(0);
v___x_199_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__59);
v___x_200_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_200_, 0, v___x_199_);
lean_ctor_set(v___x_200_, 1, v___x_198_);
return v___x_200_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__62(void){
_start:
{
lean_object* v___x_202_; lean_object* v___x_203_; 
v___x_202_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__61));
v___x_203_ = l_String_toRawSubstring_x27(v___x_202_);
return v___x_203_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__70(void){
_start:
{
lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; 
v___x_224_ = lean_unsigned_to_nat(3055662861u);
v___x_225_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__69));
v___x_226_ = l_Lean_Name_num___override(v___x_225_, v___x_224_);
return v___x_226_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__71(void){
_start:
{
lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; 
v___x_227_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24));
v___x_228_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__70, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__70_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__70);
v___x_229_ = l_Lean_Name_str___override(v___x_228_, v___x_227_);
return v___x_229_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__72(void){
_start:
{
lean_object* v___x_230_; lean_object* v___x_231_; lean_object* v___x_232_; 
v___x_230_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26));
v___x_231_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__71, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__71_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__71);
v___x_232_ = l_Lean_Name_str___override(v___x_231_, v___x_230_);
return v___x_232_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__73(void){
_start:
{
lean_object* v___x_233_; lean_object* v___x_234_; lean_object* v___x_235_; 
v___x_233_ = lean_unsigned_to_nat(60u);
v___x_234_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__72, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__72_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__72);
v___x_235_ = l_Lean_Name_num___override(v___x_234_, v___x_233_);
return v___x_235_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__74(void){
_start:
{
lean_object* v___x_236_; lean_object* v___x_237_; lean_object* v___x_238_; 
v___x_236_ = lean_box(0);
v___x_237_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__73, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__73_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__73);
v___x_238_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_238_, 0, v___x_237_);
lean_ctor_set(v___x_238_, 1, v___x_236_);
return v___x_238_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__75(void){
_start:
{
lean_object* v___x_239_; lean_object* v___x_240_; lean_object* v___x_241_; 
v___x_239_ = lean_box(0);
v___x_240_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__74, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__74_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__74);
v___x_241_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_241_, 0, v___x_240_);
lean_ctor_set(v___x_241_, 1, v___x_239_);
return v___x_241_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__77(void){
_start:
{
lean_object* v___x_243_; lean_object* v___x_244_; 
v___x_243_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__76));
v___x_244_ = l_String_toRawSubstring_x27(v___x_243_);
return v___x_244_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__85(void){
_start:
{
lean_object* v___x_265_; lean_object* v___x_266_; lean_object* v___x_267_; 
v___x_265_ = lean_unsigned_to_nat(3055662861u);
v___x_266_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__84));
v___x_267_ = l_Lean_Name_num___override(v___x_266_, v___x_265_);
return v___x_267_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__86(void){
_start:
{
lean_object* v___x_268_; lean_object* v___x_269_; lean_object* v___x_270_; 
v___x_268_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24));
v___x_269_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__85, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__85_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__85);
v___x_270_ = l_Lean_Name_str___override(v___x_269_, v___x_268_);
return v___x_270_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__87(void){
_start:
{
lean_object* v___x_271_; lean_object* v___x_272_; lean_object* v___x_273_; 
v___x_271_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26));
v___x_272_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__86, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__86_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__86);
v___x_273_ = l_Lean_Name_str___override(v___x_272_, v___x_271_);
return v___x_273_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__88(void){
_start:
{
lean_object* v___x_274_; lean_object* v___x_275_; lean_object* v___x_276_; 
v___x_274_ = lean_unsigned_to_nat(61u);
v___x_275_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__87, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__87_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__87);
v___x_276_ = l_Lean_Name_num___override(v___x_275_, v___x_274_);
return v___x_276_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__89(void){
_start:
{
lean_object* v___x_277_; lean_object* v___x_278_; lean_object* v___x_279_; 
v___x_277_ = lean_box(0);
v___x_278_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__88, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__88_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__88);
v___x_279_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_279_, 0, v___x_278_);
lean_ctor_set(v___x_279_, 1, v___x_277_);
return v___x_279_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__90(void){
_start:
{
lean_object* v___x_280_; lean_object* v___x_281_; lean_object* v___x_282_; 
v___x_280_ = lean_box(0);
v___x_281_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__89, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__89_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__89);
v___x_282_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_282_, 0, v___x_281_);
lean_ctor_set(v___x_282_, 1, v___x_280_);
return v___x_282_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__92(void){
_start:
{
lean_object* v___x_284_; lean_object* v___x_285_; 
v___x_284_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__91));
v___x_285_ = l_String_toRawSubstring_x27(v___x_284_);
return v___x_285_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__100(void){
_start:
{
lean_object* v___x_306_; lean_object* v___x_307_; lean_object* v___x_308_; 
v___x_306_ = lean_unsigned_to_nat(3055662861u);
v___x_307_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__99));
v___x_308_ = l_Lean_Name_num___override(v___x_307_, v___x_306_);
return v___x_308_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__101(void){
_start:
{
lean_object* v___x_309_; lean_object* v___x_310_; lean_object* v___x_311_; 
v___x_309_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24));
v___x_310_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__100, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__100_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__100);
v___x_311_ = l_Lean_Name_str___override(v___x_310_, v___x_309_);
return v___x_311_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__102(void){
_start:
{
lean_object* v___x_312_; lean_object* v___x_313_; lean_object* v___x_314_; 
v___x_312_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26));
v___x_313_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__101, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__101_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__101);
v___x_314_ = l_Lean_Name_str___override(v___x_313_, v___x_312_);
return v___x_314_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__103(void){
_start:
{
lean_object* v___x_315_; lean_object* v___x_316_; lean_object* v___x_317_; 
v___x_315_ = lean_unsigned_to_nat(62u);
v___x_316_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__102, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__102_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__102);
v___x_317_ = l_Lean_Name_num___override(v___x_316_, v___x_315_);
return v___x_317_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__104(void){
_start:
{
lean_object* v___x_318_; lean_object* v___x_319_; lean_object* v___x_320_; 
v___x_318_ = lean_box(0);
v___x_319_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__103, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__103_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__103);
v___x_320_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_320_, 0, v___x_319_);
lean_ctor_set(v___x_320_, 1, v___x_318_);
return v___x_320_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__105(void){
_start:
{
lean_object* v___x_321_; lean_object* v___x_322_; lean_object* v___x_323_; 
v___x_321_ = lean_box(0);
v___x_322_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__104, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__104_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__104);
v___x_323_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_323_, 0, v___x_322_);
lean_ctor_set(v___x_323_, 1, v___x_321_);
return v___x_323_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__107(void){
_start:
{
lean_object* v___x_325_; lean_object* v___x_326_; 
v___x_325_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__106));
v___x_326_ = l_String_toRawSubstring_x27(v___x_325_);
return v___x_326_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__115(void){
_start:
{
lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; 
v___x_347_ = lean_unsigned_to_nat(3055662861u);
v___x_348_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__114));
v___x_349_ = l_Lean_Name_num___override(v___x_348_, v___x_347_);
return v___x_349_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__116(void){
_start:
{
lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; 
v___x_350_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24));
v___x_351_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__115, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__115_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__115);
v___x_352_ = l_Lean_Name_str___override(v___x_351_, v___x_350_);
return v___x_352_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__117(void){
_start:
{
lean_object* v___x_353_; lean_object* v___x_354_; lean_object* v___x_355_; 
v___x_353_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26));
v___x_354_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__116, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__116_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__116);
v___x_355_ = l_Lean_Name_str___override(v___x_354_, v___x_353_);
return v___x_355_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__118(void){
_start:
{
lean_object* v___x_356_; lean_object* v___x_357_; lean_object* v___x_358_; 
v___x_356_ = lean_unsigned_to_nat(63u);
v___x_357_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__117, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__117_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__117);
v___x_358_ = l_Lean_Name_num___override(v___x_357_, v___x_356_);
return v___x_358_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__119(void){
_start:
{
lean_object* v___x_359_; lean_object* v___x_360_; lean_object* v___x_361_; 
v___x_359_ = lean_box(0);
v___x_360_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__118, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__118_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__118);
v___x_361_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_361_, 0, v___x_360_);
lean_ctor_set(v___x_361_, 1, v___x_359_);
return v___x_361_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__120(void){
_start:
{
lean_object* v___x_362_; lean_object* v___x_363_; lean_object* v___x_364_; 
v___x_362_ = lean_box(0);
v___x_363_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__119, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__119_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__119);
v___x_364_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_364_, 0, v___x_363_);
lean_ctor_set(v___x_364_, 1, v___x_362_);
return v___x_364_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__122(void){
_start:
{
lean_object* v___x_366_; lean_object* v___x_367_; 
v___x_366_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__121));
v___x_367_ = l_String_toRawSubstring_x27(v___x_366_);
return v___x_367_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__130(void){
_start:
{
lean_object* v___x_388_; lean_object* v___x_389_; lean_object* v___x_390_; 
v___x_388_ = lean_unsigned_to_nat(3055662861u);
v___x_389_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__129));
v___x_390_ = l_Lean_Name_num___override(v___x_389_, v___x_388_);
return v___x_390_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__131(void){
_start:
{
lean_object* v___x_391_; lean_object* v___x_392_; lean_object* v___x_393_; 
v___x_391_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__24));
v___x_392_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__130, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__130_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__130);
v___x_393_ = l_Lean_Name_str___override(v___x_392_, v___x_391_);
return v___x_393_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__132(void){
_start:
{
lean_object* v___x_394_; lean_object* v___x_395_; lean_object* v___x_396_; 
v___x_394_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__26));
v___x_395_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__131, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__131_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__131);
v___x_396_ = l_Lean_Name_str___override(v___x_395_, v___x_394_);
return v___x_396_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__133(void){
_start:
{
lean_object* v___x_397_; lean_object* v___x_398_; lean_object* v___x_399_; 
v___x_397_ = lean_unsigned_to_nat(65u);
v___x_398_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__132, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__132_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__132);
v___x_399_ = l_Lean_Name_num___override(v___x_398_, v___x_397_);
return v___x_399_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__134(void){
_start:
{
lean_object* v___x_400_; lean_object* v___x_401_; lean_object* v___x_402_; 
v___x_400_ = lean_box(0);
v___x_401_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__133, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__133_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__133);
v___x_402_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_402_, 0, v___x_401_);
lean_ctor_set(v___x_402_, 1, v___x_400_);
return v___x_402_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__135(void){
_start:
{
lean_object* v___x_403_; lean_object* v___x_404_; lean_object* v___x_405_; 
v___x_403_ = lean_box(0);
v___x_404_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__134, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__134_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__134);
v___x_405_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_405_, 0, v___x_404_);
lean_ctor_set(v___x_405_, 1, v___x_403_);
return v___x_405_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1(lean_object* v_x_406_, lean_object* v_a_407_, lean_object* v_a_408_){
_start:
{
lean_object* v___x_409_; uint8_t v___x_410_; 
v___x_409_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__17));
v___x_410_ = l_Lean_Syntax_isOfKind(v_x_406_, v___x_409_);
if (v___x_410_ == 0)
{
lean_object* v___x_411_; lean_object* v___x_412_; 
v___x_411_ = lean_box(1);
v___x_412_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_412_, 0, v___x_411_);
lean_ctor_set(v___x_412_, 1, v_a_408_);
return v___x_412_;
}
else
{
lean_object* v_quotContext_413_; lean_object* v_currMacroScope_414_; lean_object* v_ref_415_; uint8_t v___x_416_; lean_object* v___x_417_; lean_object* v___x_418_; lean_object* v___x_419_; lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; lean_object* v___x_426_; lean_object* v___x_427_; lean_object* v___x_428_; lean_object* v___x_429_; lean_object* v___x_430_; lean_object* v___x_431_; lean_object* v___x_432_; lean_object* v___x_433_; lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; lean_object* v___x_442_; lean_object* v___x_443_; lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___x_446_; lean_object* v___x_447_; lean_object* v___x_448_; lean_object* v___x_449_; lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; lean_object* v___x_456_; lean_object* v___x_457_; lean_object* v___x_458_; lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; lean_object* v___x_462_; lean_object* v___x_463_; lean_object* v___x_464_; lean_object* v___x_465_; lean_object* v___x_466_; lean_object* v___x_467_; 
v_quotContext_413_ = lean_ctor_get(v_a_407_, 1);
v_currMacroScope_414_ = lean_ctor_get(v_a_407_, 2);
v_ref_415_ = lean_ctor_get(v_a_407_, 5);
v___x_416_ = 0;
v___x_417_ = l_Lean_SourceInfo_fromRef(v_ref_415_, v___x_416_);
v___x_418_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4));
v___x_419_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__6);
v___x_420_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__7));
lean_inc_n(v_currMacroScope_414_, 9);
lean_inc_n(v_quotContext_413_, 9);
v___x_421_ = l_Lean_addMacroScope(v_quotContext_413_, v___x_420_, v_currMacroScope_414_);
v___x_422_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__10));
lean_inc_n(v___x_417_, 10);
v___x_423_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_423_, 0, v___x_417_);
lean_ctor_set(v___x_423_, 1, v___x_419_);
lean_ctor_set(v___x_423_, 2, v___x_421_);
lean_ctor_set(v___x_423_, 3, v___x_422_);
v___x_424_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__12));
v___x_425_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__14);
v___x_426_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__15));
v___x_427_ = l_Lean_addMacroScope(v_quotContext_413_, v___x_426_, v_currMacroScope_414_);
v___x_428_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__30);
v___x_429_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_429_, 0, v___x_417_);
lean_ctor_set(v___x_429_, 1, v___x_425_);
lean_ctor_set(v___x_429_, 2, v___x_427_);
lean_ctor_set(v___x_429_, 3, v___x_428_);
v___x_430_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__32);
v___x_431_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__33));
v___x_432_ = l_Lean_addMacroScope(v_quotContext_413_, v___x_431_, v_currMacroScope_414_);
v___x_433_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__45, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__45_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__45);
v___x_434_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_434_, 0, v___x_417_);
lean_ctor_set(v___x_434_, 1, v___x_430_);
lean_ctor_set(v___x_434_, 2, v___x_432_);
lean_ctor_set(v___x_434_, 3, v___x_433_);
v___x_435_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__47);
v___x_436_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__48));
v___x_437_ = l_Lean_addMacroScope(v_quotContext_413_, v___x_436_, v_currMacroScope_414_);
v___x_438_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__60, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__60_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__60);
v___x_439_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_439_, 0, v___x_417_);
lean_ctor_set(v___x_439_, 1, v___x_435_);
lean_ctor_set(v___x_439_, 2, v___x_437_);
lean_ctor_set(v___x_439_, 3, v___x_438_);
v___x_440_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__62, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__62_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__62);
v___x_441_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__63));
v___x_442_ = l_Lean_addMacroScope(v_quotContext_413_, v___x_441_, v_currMacroScope_414_);
v___x_443_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__75, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__75_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__75);
v___x_444_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_444_, 0, v___x_417_);
lean_ctor_set(v___x_444_, 1, v___x_440_);
lean_ctor_set(v___x_444_, 2, v___x_442_);
lean_ctor_set(v___x_444_, 3, v___x_443_);
v___x_445_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__77, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__77_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__77);
v___x_446_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__78));
v___x_447_ = l_Lean_addMacroScope(v_quotContext_413_, v___x_446_, v_currMacroScope_414_);
v___x_448_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__90, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__90_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__90);
v___x_449_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_449_, 0, v___x_417_);
lean_ctor_set(v___x_449_, 1, v___x_445_);
lean_ctor_set(v___x_449_, 2, v___x_447_);
lean_ctor_set(v___x_449_, 3, v___x_448_);
v___x_450_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__92, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__92_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__92);
v___x_451_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__93));
v___x_452_ = l_Lean_addMacroScope(v_quotContext_413_, v___x_451_, v_currMacroScope_414_);
v___x_453_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__105, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__105_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__105);
v___x_454_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_454_, 0, v___x_417_);
lean_ctor_set(v___x_454_, 1, v___x_450_);
lean_ctor_set(v___x_454_, 2, v___x_452_);
lean_ctor_set(v___x_454_, 3, v___x_453_);
v___x_455_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__107, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__107_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__107);
v___x_456_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__108));
v___x_457_ = l_Lean_addMacroScope(v_quotContext_413_, v___x_456_, v_currMacroScope_414_);
v___x_458_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__120, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__120_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__120);
v___x_459_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_459_, 0, v___x_417_);
lean_ctor_set(v___x_459_, 1, v___x_455_);
lean_ctor_set(v___x_459_, 2, v___x_457_);
lean_ctor_set(v___x_459_, 3, v___x_458_);
v___x_460_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__122, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__122_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__122);
v___x_461_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__123));
v___x_462_ = l_Lean_addMacroScope(v_quotContext_413_, v___x_461_, v_currMacroScope_414_);
v___x_463_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__135, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__135_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__135);
v___x_464_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_464_, 0, v___x_417_);
lean_ctor_set(v___x_464_, 1, v___x_460_);
lean_ctor_set(v___x_464_, 2, v___x_462_);
lean_ctor_set(v___x_464_, 3, v___x_463_);
v___x_465_ = l_Lean_Syntax_node8(v___x_417_, v___x_424_, v___x_429_, v___x_434_, v___x_439_, v___x_444_, v___x_449_, v___x_454_, v___x_459_, v___x_464_);
v___x_466_ = l_Lean_Syntax_node2(v___x_417_, v___x_418_, v___x_423_, v___x_465_);
v___x_467_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_467_, 0, v___x_466_);
lean_ctor_set(v___x_467_, 1, v_a_408_);
return v___x_467_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___boxed(lean_object* v_x_468_, lean_object* v_a_469_, lean_object* v_a_470_){
_start:
{
lean_object* v_res_471_; 
v_res_471_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1(v_x_468_, v_a_469_, v_a_470_);
lean_dec_ref(v_a_469_);
return v_res_471_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1(lean_object* v_x_475_, lean_object* v_a_476_, lean_object* v_a_477_){
_start:
{
lean_object* v___x_478_; uint8_t v___x_479_; 
v___x_478_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4));
lean_inc(v_x_475_);
v___x_479_ = l_Lean_Syntax_isOfKind(v_x_475_, v___x_478_);
if (v___x_479_ == 0)
{
lean_object* v___x_480_; lean_object* v___x_481_; 
lean_dec(v_x_475_);
v___x_480_ = lean_box(0);
v___x_481_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_481_, 0, v___x_480_);
lean_ctor_set(v___x_481_, 1, v_a_477_);
return v___x_481_;
}
else
{
lean_object* v___x_482_; lean_object* v___x_483_; lean_object* v___x_484_; uint8_t v___x_485_; 
v___x_482_ = lean_unsigned_to_nat(0u);
v___x_483_ = l_Lean_Syntax_getArg(v_x_475_, v___x_482_);
v___x_484_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___closed__1));
lean_inc(v___x_483_);
v___x_485_ = l_Lean_Syntax_isOfKind(v___x_483_, v___x_484_);
if (v___x_485_ == 0)
{
lean_object* v___x_486_; lean_object* v___x_487_; 
lean_dec(v___x_483_);
lean_dec(v_x_475_);
v___x_486_ = lean_box(0);
v___x_487_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_487_, 0, v___x_486_);
lean_ctor_set(v___x_487_, 1, v_a_477_);
return v___x_487_;
}
else
{
lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; uint8_t v___x_491_; 
v___x_488_ = lean_unsigned_to_nat(1u);
v___x_489_ = l_Lean_Syntax_getArg(v_x_475_, v___x_488_);
lean_dec(v_x_475_);
v___x_490_ = lean_unsigned_to_nat(8u);
lean_inc(v___x_489_);
v___x_491_ = l_Lean_Syntax_matchesNull(v___x_489_, v___x_490_);
if (v___x_491_ == 0)
{
lean_object* v___x_492_; lean_object* v___x_493_; 
lean_dec(v___x_489_);
lean_dec(v___x_483_);
v___x_492_ = lean_box(0);
v___x_493_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_493_, 0, v___x_492_);
lean_ctor_set(v___x_493_, 1, v_a_477_);
return v___x_493_;
}
else
{
lean_object* v___x_494_; lean_object* v___x_495_; uint8_t v___x_496_; 
v___x_494_ = l_Lean_Syntax_getArg(v___x_489_, v___x_482_);
v___x_495_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__15));
v___x_496_ = l_Lean_Syntax_matchesIdent(v___x_494_, v___x_495_);
lean_dec(v___x_494_);
if (v___x_496_ == 0)
{
lean_object* v___x_497_; lean_object* v___x_498_; 
lean_dec(v___x_489_);
lean_dec(v___x_483_);
v___x_497_ = lean_box(0);
v___x_498_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_498_, 0, v___x_497_);
lean_ctor_set(v___x_498_, 1, v_a_477_);
return v___x_498_;
}
else
{
lean_object* v___x_499_; lean_object* v___x_500_; uint8_t v___x_501_; 
v___x_499_ = l_Lean_Syntax_getArg(v___x_489_, v___x_488_);
v___x_500_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__33));
v___x_501_ = l_Lean_Syntax_matchesIdent(v___x_499_, v___x_500_);
lean_dec(v___x_499_);
if (v___x_501_ == 0)
{
lean_object* v___x_502_; lean_object* v___x_503_; 
lean_dec(v___x_489_);
lean_dec(v___x_483_);
v___x_502_ = lean_box(0);
v___x_503_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_503_, 0, v___x_502_);
lean_ctor_set(v___x_503_, 1, v_a_477_);
return v___x_503_;
}
else
{
lean_object* v___x_504_; lean_object* v___x_505_; lean_object* v___x_506_; uint8_t v___x_507_; 
v___x_504_ = lean_unsigned_to_nat(2u);
v___x_505_ = l_Lean_Syntax_getArg(v___x_489_, v___x_504_);
v___x_506_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__48));
v___x_507_ = l_Lean_Syntax_matchesIdent(v___x_505_, v___x_506_);
lean_dec(v___x_505_);
if (v___x_507_ == 0)
{
lean_object* v___x_508_; lean_object* v___x_509_; 
lean_dec(v___x_489_);
lean_dec(v___x_483_);
v___x_508_ = lean_box(0);
v___x_509_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_509_, 0, v___x_508_);
lean_ctor_set(v___x_509_, 1, v_a_477_);
return v___x_509_;
}
else
{
lean_object* v___x_510_; lean_object* v___x_511_; lean_object* v___x_512_; uint8_t v___x_513_; 
v___x_510_ = lean_unsigned_to_nat(3u);
v___x_511_ = l_Lean_Syntax_getArg(v___x_489_, v___x_510_);
v___x_512_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__63));
v___x_513_ = l_Lean_Syntax_matchesIdent(v___x_511_, v___x_512_);
lean_dec(v___x_511_);
if (v___x_513_ == 0)
{
lean_object* v___x_514_; lean_object* v___x_515_; 
lean_dec(v___x_489_);
lean_dec(v___x_483_);
v___x_514_ = lean_box(0);
v___x_515_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_515_, 0, v___x_514_);
lean_ctor_set(v___x_515_, 1, v_a_477_);
return v___x_515_;
}
else
{
lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; uint8_t v___x_519_; 
v___x_516_ = lean_unsigned_to_nat(4u);
v___x_517_ = l_Lean_Syntax_getArg(v___x_489_, v___x_516_);
v___x_518_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__78));
v___x_519_ = l_Lean_Syntax_matchesIdent(v___x_517_, v___x_518_);
lean_dec(v___x_517_);
if (v___x_519_ == 0)
{
lean_object* v___x_520_; lean_object* v___x_521_; 
lean_dec(v___x_489_);
lean_dec(v___x_483_);
v___x_520_ = lean_box(0);
v___x_521_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_521_, 0, v___x_520_);
lean_ctor_set(v___x_521_, 1, v_a_477_);
return v___x_521_;
}
else
{
lean_object* v___x_522_; lean_object* v___x_523_; lean_object* v___x_524_; uint8_t v___x_525_; 
v___x_522_ = lean_unsigned_to_nat(5u);
v___x_523_ = l_Lean_Syntax_getArg(v___x_489_, v___x_522_);
v___x_524_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__93));
v___x_525_ = l_Lean_Syntax_matchesIdent(v___x_523_, v___x_524_);
lean_dec(v___x_523_);
if (v___x_525_ == 0)
{
lean_object* v___x_526_; lean_object* v___x_527_; 
lean_dec(v___x_489_);
lean_dec(v___x_483_);
v___x_526_ = lean_box(0);
v___x_527_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_527_, 0, v___x_526_);
lean_ctor_set(v___x_527_, 1, v_a_477_);
return v___x_527_;
}
else
{
lean_object* v___x_528_; lean_object* v___x_529_; lean_object* v___x_530_; uint8_t v___x_531_; 
v___x_528_ = lean_unsigned_to_nat(6u);
v___x_529_ = l_Lean_Syntax_getArg(v___x_489_, v___x_528_);
v___x_530_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__108));
v___x_531_ = l_Lean_Syntax_matchesIdent(v___x_529_, v___x_530_);
lean_dec(v___x_529_);
if (v___x_531_ == 0)
{
lean_object* v___x_532_; lean_object* v___x_533_; 
lean_dec(v___x_489_);
lean_dec(v___x_483_);
v___x_532_ = lean_box(0);
v___x_533_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_533_, 0, v___x_532_);
lean_ctor_set(v___x_533_, 1, v_a_477_);
return v___x_533_;
}
else
{
lean_object* v___x_534_; lean_object* v___x_535_; lean_object* v___x_536_; uint8_t v___x_537_; 
v___x_534_ = lean_unsigned_to_nat(7u);
v___x_535_ = l_Lean_Syntax_getArg(v___x_489_, v___x_534_);
lean_dec(v___x_489_);
v___x_536_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__123));
v___x_537_ = l_Lean_Syntax_matchesIdent(v___x_535_, v___x_536_);
lean_dec(v___x_535_);
if (v___x_537_ == 0)
{
lean_object* v___x_538_; lean_object* v___x_539_; 
lean_dec(v___x_483_);
v___x_538_ = lean_box(0);
v___x_539_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_539_, 0, v___x_538_);
lean_ctor_set(v___x_539_, 1, v_a_477_);
return v___x_539_;
}
else
{
lean_object* v_ref_540_; uint8_t v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_544_; lean_object* v___x_545_; lean_object* v___x_546_; lean_object* v___x_547_; 
v_ref_540_ = l_Lean_replaceRef(v___x_483_, v_a_476_);
lean_dec(v___x_483_);
v___x_541_ = 0;
v___x_542_ = l_Lean_SourceInfo_fromRef(v_ref_540_, v___x_541_);
lean_dec(v_ref_540_);
v___x_543_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__17));
v___x_544_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termRw___closed__18));
lean_inc(v___x_542_);
v___x_545_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_545_, 0, v___x_542_);
lean_ctor_set(v___x_545_, 1, v___x_544_);
v___x_546_ = l_Lean_Syntax_node1(v___x_542_, v___x_543_, v___x_545_);
v___x_547_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_547_, 0, v___x_546_);
lean_ctor_set(v___x_547_, 1, v_a_477_);
return v___x_547_;
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___boxed(lean_object* v_x_548_, lean_object* v_a_549_, lean_object* v_a_550_){
_start:
{
lean_object* v_res_551_; 
v_res_551_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1(v_x_548_, v_a_549_, v_a_550_);
lean_dec(v_a_549_);
return v_res_551_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__1(void){
_start:
{
lean_object* v___x_565_; lean_object* v___x_566_; 
v___x_565_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__0));
v___x_566_ = l_String_toRawSubstring_x27(v___x_565_);
return v___x_566_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1(lean_object* v_x_580_, lean_object* v_a_581_, lean_object* v_a_582_){
_start:
{
lean_object* v___x_583_; uint8_t v___x_584_; 
v___x_583_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__1));
v___x_584_ = l_Lean_Syntax_isOfKind(v_x_580_, v___x_583_);
if (v___x_584_ == 0)
{
lean_object* v___x_585_; lean_object* v___x_586_; 
v___x_585_ = lean_box(1);
v___x_586_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_586_, 0, v___x_585_);
lean_ctor_set(v___x_586_, 1, v_a_582_);
return v___x_586_;
}
else
{
lean_object* v_quotContext_587_; lean_object* v_currMacroScope_588_; lean_object* v_ref_589_; uint8_t v___x_590_; lean_object* v___x_591_; lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; lean_object* v___x_624_; lean_object* v___x_625_; lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; 
v_quotContext_587_ = lean_ctor_get(v_a_581_, 1);
v_currMacroScope_588_ = lean_ctor_get(v_a_581_, 2);
v_ref_589_ = lean_ctor_get(v_a_581_, 5);
v___x_590_ = 0;
v___x_591_ = l_Lean_SourceInfo_fromRef(v_ref_589_, v___x_590_);
v___x_592_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4));
v___x_593_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__1);
v___x_594_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__2));
lean_inc_n(v_currMacroScope_588_, 9);
lean_inc_n(v_quotContext_587_, 9);
v___x_595_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_594_, v_currMacroScope_588_);
v___x_596_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___closed__5));
lean_inc_n(v___x_591_, 10);
v___x_597_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_597_, 0, v___x_591_);
lean_ctor_set(v___x_597_, 1, v___x_593_);
lean_ctor_set(v___x_597_, 2, v___x_595_);
lean_ctor_set(v___x_597_, 3, v___x_596_);
v___x_598_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__12));
v___x_599_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__14);
v___x_600_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__15));
v___x_601_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_600_, v_currMacroScope_588_);
v___x_602_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__30);
v___x_603_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_603_, 0, v___x_591_);
lean_ctor_set(v___x_603_, 1, v___x_599_);
lean_ctor_set(v___x_603_, 2, v___x_601_);
lean_ctor_set(v___x_603_, 3, v___x_602_);
v___x_604_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__32);
v___x_605_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__33));
v___x_606_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_605_, v_currMacroScope_588_);
v___x_607_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__45, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__45_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__45);
v___x_608_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_608_, 0, v___x_591_);
lean_ctor_set(v___x_608_, 1, v___x_604_);
lean_ctor_set(v___x_608_, 2, v___x_606_);
lean_ctor_set(v___x_608_, 3, v___x_607_);
v___x_609_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__47);
v___x_610_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__48));
v___x_611_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_610_, v_currMacroScope_588_);
v___x_612_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__60, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__60_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__60);
v___x_613_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_613_, 0, v___x_591_);
lean_ctor_set(v___x_613_, 1, v___x_609_);
lean_ctor_set(v___x_613_, 2, v___x_611_);
lean_ctor_set(v___x_613_, 3, v___x_612_);
v___x_614_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__62, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__62_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__62);
v___x_615_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__63));
v___x_616_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_615_, v_currMacroScope_588_);
v___x_617_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__75, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__75_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__75);
v___x_618_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_618_, 0, v___x_591_);
lean_ctor_set(v___x_618_, 1, v___x_614_);
lean_ctor_set(v___x_618_, 2, v___x_616_);
lean_ctor_set(v___x_618_, 3, v___x_617_);
v___x_619_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__77, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__77_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__77);
v___x_620_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__78));
v___x_621_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_620_, v_currMacroScope_588_);
v___x_622_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__90, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__90_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__90);
v___x_623_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_623_, 0, v___x_591_);
lean_ctor_set(v___x_623_, 1, v___x_619_);
lean_ctor_set(v___x_623_, 2, v___x_621_);
lean_ctor_set(v___x_623_, 3, v___x_622_);
v___x_624_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__92, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__92_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__92);
v___x_625_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__93));
v___x_626_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_625_, v_currMacroScope_588_);
v___x_627_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__105, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__105_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__105);
v___x_628_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_628_, 0, v___x_591_);
lean_ctor_set(v___x_628_, 1, v___x_624_);
lean_ctor_set(v___x_628_, 2, v___x_626_);
lean_ctor_set(v___x_628_, 3, v___x_627_);
v___x_629_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__107, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__107_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__107);
v___x_630_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__108));
v___x_631_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_630_, v_currMacroScope_588_);
v___x_632_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__120, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__120_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__120);
v___x_633_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_633_, 0, v___x_591_);
lean_ctor_set(v___x_633_, 1, v___x_629_);
lean_ctor_set(v___x_633_, 2, v___x_631_);
lean_ctor_set(v___x_633_, 3, v___x_632_);
v___x_634_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__122, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__122_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__122);
v___x_635_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__123));
v___x_636_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_635_, v_currMacroScope_588_);
v___x_637_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__135, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__135_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__135);
v___x_638_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_638_, 0, v___x_591_);
lean_ctor_set(v___x_638_, 1, v___x_634_);
lean_ctor_set(v___x_638_, 2, v___x_636_);
lean_ctor_set(v___x_638_, 3, v___x_637_);
v___x_639_ = l_Lean_Syntax_node8(v___x_591_, v___x_598_, v___x_603_, v___x_608_, v___x_613_, v___x_618_, v___x_623_, v___x_628_, v___x_633_, v___x_638_);
v___x_640_ = l_Lean_Syntax_node2(v___x_591_, v___x_592_, v___x_597_, v___x_639_);
v___x_641_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_641_, 0, v___x_640_);
lean_ctor_set(v___x_641_, 1, v_a_582_);
return v___x_641_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1___boxed(lean_object* v_x_642_, lean_object* v_a_643_, lean_object* v_a_644_){
_start:
{
lean_object* v_res_645_; 
v_res_645_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termMo__1(v_x_642_, v_a_643_, v_a_644_);
lean_dec_ref(v_a_643_);
return v_res_645_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__MoN__1(lean_object* v_x_646_, lean_object* v_a_647_, lean_object* v_a_648_){
_start:
{
lean_object* v___x_649_; uint8_t v___x_650_; 
v___x_649_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__4));
lean_inc(v_x_646_);
v___x_650_ = l_Lean_Syntax_isOfKind(v_x_646_, v___x_649_);
if (v___x_650_ == 0)
{
lean_object* v___x_651_; lean_object* v___x_652_; 
lean_dec(v_x_646_);
v___x_651_ = lean_box(0);
v___x_652_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_652_, 0, v___x_651_);
lean_ctor_set(v___x_652_, 1, v_a_648_);
return v___x_652_;
}
else
{
lean_object* v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; uint8_t v___x_656_; 
v___x_653_ = lean_unsigned_to_nat(0u);
v___x_654_ = l_Lean_Syntax_getArg(v_x_646_, v___x_653_);
v___x_655_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__RwN__1___closed__1));
lean_inc(v___x_654_);
v___x_656_ = l_Lean_Syntax_isOfKind(v___x_654_, v___x_655_);
if (v___x_656_ == 0)
{
lean_object* v___x_657_; lean_object* v___x_658_; 
lean_dec(v___x_654_);
lean_dec(v_x_646_);
v___x_657_ = lean_box(0);
v___x_658_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_658_, 0, v___x_657_);
lean_ctor_set(v___x_658_, 1, v_a_648_);
return v___x_658_;
}
else
{
lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v___x_661_; uint8_t v___x_662_; 
v___x_659_ = lean_unsigned_to_nat(1u);
v___x_660_ = l_Lean_Syntax_getArg(v_x_646_, v___x_659_);
lean_dec(v_x_646_);
v___x_661_ = lean_unsigned_to_nat(8u);
lean_inc(v___x_660_);
v___x_662_ = l_Lean_Syntax_matchesNull(v___x_660_, v___x_661_);
if (v___x_662_ == 0)
{
lean_object* v___x_663_; lean_object* v___x_664_; 
lean_dec(v___x_660_);
lean_dec(v___x_654_);
v___x_663_ = lean_box(0);
v___x_664_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_664_, 0, v___x_663_);
lean_ctor_set(v___x_664_, 1, v_a_648_);
return v___x_664_;
}
else
{
lean_object* v___x_665_; lean_object* v___x_666_; uint8_t v___x_667_; 
v___x_665_ = l_Lean_Syntax_getArg(v___x_660_, v___x_653_);
v___x_666_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__15));
v___x_667_ = l_Lean_Syntax_matchesIdent(v___x_665_, v___x_666_);
lean_dec(v___x_665_);
if (v___x_667_ == 0)
{
lean_object* v___x_668_; lean_object* v___x_669_; 
lean_dec(v___x_660_);
lean_dec(v___x_654_);
v___x_668_ = lean_box(0);
v___x_669_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_669_, 0, v___x_668_);
lean_ctor_set(v___x_669_, 1, v_a_648_);
return v___x_669_;
}
else
{
lean_object* v___x_670_; lean_object* v___x_671_; uint8_t v___x_672_; 
v___x_670_ = l_Lean_Syntax_getArg(v___x_660_, v___x_659_);
v___x_671_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__33));
v___x_672_ = l_Lean_Syntax_matchesIdent(v___x_670_, v___x_671_);
lean_dec(v___x_670_);
if (v___x_672_ == 0)
{
lean_object* v___x_673_; lean_object* v___x_674_; 
lean_dec(v___x_660_);
lean_dec(v___x_654_);
v___x_673_ = lean_box(0);
v___x_674_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_674_, 0, v___x_673_);
lean_ctor_set(v___x_674_, 1, v_a_648_);
return v___x_674_;
}
else
{
lean_object* v___x_675_; lean_object* v___x_676_; lean_object* v___x_677_; uint8_t v___x_678_; 
v___x_675_ = lean_unsigned_to_nat(2u);
v___x_676_ = l_Lean_Syntax_getArg(v___x_660_, v___x_675_);
v___x_677_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__48));
v___x_678_ = l_Lean_Syntax_matchesIdent(v___x_676_, v___x_677_);
lean_dec(v___x_676_);
if (v___x_678_ == 0)
{
lean_object* v___x_679_; lean_object* v___x_680_; 
lean_dec(v___x_660_);
lean_dec(v___x_654_);
v___x_679_ = lean_box(0);
v___x_680_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_680_, 0, v___x_679_);
lean_ctor_set(v___x_680_, 1, v_a_648_);
return v___x_680_;
}
else
{
lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; uint8_t v___x_684_; 
v___x_681_ = lean_unsigned_to_nat(3u);
v___x_682_ = l_Lean_Syntax_getArg(v___x_660_, v___x_681_);
v___x_683_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__63));
v___x_684_ = l_Lean_Syntax_matchesIdent(v___x_682_, v___x_683_);
lean_dec(v___x_682_);
if (v___x_684_ == 0)
{
lean_object* v___x_685_; lean_object* v___x_686_; 
lean_dec(v___x_660_);
lean_dec(v___x_654_);
v___x_685_ = lean_box(0);
v___x_686_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_686_, 0, v___x_685_);
lean_ctor_set(v___x_686_, 1, v_a_648_);
return v___x_686_;
}
else
{
lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; uint8_t v___x_690_; 
v___x_687_ = lean_unsigned_to_nat(4u);
v___x_688_ = l_Lean_Syntax_getArg(v___x_660_, v___x_687_);
v___x_689_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__78));
v___x_690_ = l_Lean_Syntax_matchesIdent(v___x_688_, v___x_689_);
lean_dec(v___x_688_);
if (v___x_690_ == 0)
{
lean_object* v___x_691_; lean_object* v___x_692_; 
lean_dec(v___x_660_);
lean_dec(v___x_654_);
v___x_691_ = lean_box(0);
v___x_692_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_692_, 0, v___x_691_);
lean_ctor_set(v___x_692_, 1, v_a_648_);
return v___x_692_;
}
else
{
lean_object* v___x_693_; lean_object* v___x_694_; lean_object* v___x_695_; uint8_t v___x_696_; 
v___x_693_ = lean_unsigned_to_nat(5u);
v___x_694_ = l_Lean_Syntax_getArg(v___x_660_, v___x_693_);
v___x_695_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__93));
v___x_696_ = l_Lean_Syntax_matchesIdent(v___x_694_, v___x_695_);
lean_dec(v___x_694_);
if (v___x_696_ == 0)
{
lean_object* v___x_697_; lean_object* v___x_698_; 
lean_dec(v___x_660_);
lean_dec(v___x_654_);
v___x_697_ = lean_box(0);
v___x_698_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_698_, 0, v___x_697_);
lean_ctor_set(v___x_698_, 1, v_a_648_);
return v___x_698_;
}
else
{
lean_object* v___x_699_; lean_object* v___x_700_; lean_object* v___x_701_; uint8_t v___x_702_; 
v___x_699_ = lean_unsigned_to_nat(6u);
v___x_700_ = l_Lean_Syntax_getArg(v___x_660_, v___x_699_);
v___x_701_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__108));
v___x_702_ = l_Lean_Syntax_matchesIdent(v___x_700_, v___x_701_);
lean_dec(v___x_700_);
if (v___x_702_ == 0)
{
lean_object* v___x_703_; lean_object* v___x_704_; 
lean_dec(v___x_660_);
lean_dec(v___x_654_);
v___x_703_ = lean_box(0);
v___x_704_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_704_, 0, v___x_703_);
lean_ctor_set(v___x_704_, 1, v_a_648_);
return v___x_704_;
}
else
{
lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; uint8_t v___x_708_; 
v___x_705_ = lean_unsigned_to_nat(7u);
v___x_706_ = l_Lean_Syntax_getArg(v___x_660_, v___x_705_);
lean_dec(v___x_660_);
v___x_707_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______macroRules____private__TensorEngine__Proofs__NormLimit__Prog2__0__TensorEngine__Programs__NormNet__termRw__1___closed__123));
v___x_708_ = l_Lean_Syntax_matchesIdent(v___x_706_, v___x_707_);
lean_dec(v___x_706_);
if (v___x_708_ == 0)
{
lean_object* v___x_709_; lean_object* v___x_710_; 
lean_dec(v___x_654_);
v___x_709_ = lean_box(0);
v___x_710_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_710_, 0, v___x_709_);
lean_ctor_set(v___x_710_, 1, v_a_648_);
return v___x_710_;
}
else
{
lean_object* v_ref_711_; uint8_t v___x_712_; lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; 
v_ref_711_ = l_Lean_replaceRef(v___x_654_, v_a_647_);
lean_dec(v___x_654_);
v___x_712_ = 0;
v___x_713_ = l_Lean_SourceInfo_fromRef(v_ref_711_, v___x_712_);
lean_dec(v_ref_711_);
v___x_714_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__1));
v___x_715_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet_termMo___closed__2));
lean_inc(v___x_713_);
v___x_716_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_716_, 0, v___x_713_);
lean_ctor_set(v___x_716_, 1, v___x_715_);
v___x_717_ = l_Lean_Syntax_node1(v___x_713_, v___x_714_, v___x_716_);
v___x_718_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_718_, 0, v___x_717_);
lean_ctor_set(v___x_718_, 1, v_a_648_);
return v___x_718_;
}
}
}
}
}
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__MoN__1___boxed(lean_object* v_x_719_, lean_object* v_a_720_, lean_object* v_a_721_){
_start:
{
lean_object* v_res_722_; 
v_res_722_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Prog2_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Prog2______unexpand__TensorEngine__Programs__NormNet__MoN__1(v_x_719_, v_a_720_, v_a_721_);
lean_dec(v_a_720_);
return v_res_722_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormLimit_Prog(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormLimit_Prog2(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Probability_Moments_Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormLimit_Prog(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
