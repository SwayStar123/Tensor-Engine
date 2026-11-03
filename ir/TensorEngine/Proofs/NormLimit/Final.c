// Lean compiler output
// Module: TensorEngine.Proofs.NormLimit.Final
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Norm public import TensorEngine.Proofs.NormLimit.Scale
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
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesNull(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesIdent(lean_object*, lean_object*);
lean_object* l_Lean_replaceRef(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_Name_str___override(lean_object*, lean_object*);
lean_object* l_Lean_Name_num___override(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node8(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "NormLimit"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value),LEAN_SCALAR_PTR_LITERAL(141, 249, 203, 249, 213, 132, 207, 252)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "Final"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value),LEAN_SCALAR_PTR_LITERAL(85, 15, 4, 78, 108, 142, 144, 49)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(192, 13, 68, 7, 63, 57, 244, 183)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__10_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(199, 140, 177, 37, 70, 161, 107, 73)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__12_value),LEAN_SCALAR_PTR_LITERAL(228, 80, 144, 17, 27, 157, 38, 92)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__13_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "NormNet"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__14_value),LEAN_SCALAR_PTR_LITERAL(20, 12, 207, 111, 104, 253, 201, 125)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__15_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "termS"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__16_value),LEAN_SCALAR_PTR_LITERAL(68, 153, 40, 121, 214, 137, 249, 26)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "S"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__18_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__19_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__20_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__20_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "sN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__5_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__6;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(98, 149, 172, 125, 62, 140, 177, 188)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__14_value),LEAN_SCALAR_PTR_LITERAL(203, 16, 55, 144, 160, 53, 72, 161)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(114, 163, 241, 4, 25, 121, 208, 105)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "ε"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__13_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__14;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(33, 165, 244, 238, 111, 145, 45, 77)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(33, 165, 244, 238, 111, 145, 45, 77)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "_@"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(236, 26, 56, 205, 121, 166, 88, 228)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(211, 164, 226, 60, 63, 207, 113, 227)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__19_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value),LEAN_SCALAR_PTR_LITERAL(200, 10, 244, 202, 87, 210, 161, 174)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__20_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value),LEAN_SCALAR_PTR_LITERAL(170, 4, 41, 45, 215, 95, 231, 133)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__21_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value),LEAN_SCALAR_PTR_LITERAL(222, 122, 79, 223, 180, 225, 170, 141)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__22_value),((lean_object*)(((size_t)(1333121681) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(107, 55, 242, 188, 180, 101, 154, 189)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__23_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "_hygCtx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__23_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(16, 150, 56, 174, 43, 250, 156, 138)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__25_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "_hyg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__25_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(148, 110, 203, 66, 248, 80, 9, 187)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__27_value),((lean_object*)(((size_t)(56) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(208, 166, 236, 26, 197, 182, 236, 122)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__28_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__29_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__30_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termRw"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__0_value),LEAN_SCALAR_PTR_LITERAL(109, 0, 120, 75, 177, 174, 126, 35)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Rw"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "RwN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(57, 69, 54, 179, 12, 135, 22, 72)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__14_value),LEAN_SCALAR_PTR_LITERAL(203, 16, 55, 144, 160, 53, 72, 161)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(201, 105, 252, 184, 18, 127, 250, 142)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "act"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__6_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(124, 78, 98, 246, 138, 195, 132, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(124, 78, 98, 246, 138, 195, 132, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__9_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(117, 148, 74, 90, 234, 131, 169, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__10_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(182, 216, 52, 31, 135, 50, 234, 216)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value),LEAN_SCALAR_PTR_LITERAL(81, 161, 148, 179, 210, 48, 146, 13)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value),LEAN_SCALAR_PTR_LITERAL(183, 194, 71, 174, 53, 116, 187, 123)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value),LEAN_SCALAR_PTR_LITERAL(23, 14, 202, 177, 149, 199, 106, 231)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__14_value),((lean_object*)(((size_t)(1333121681) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(110, 141, 70, 222, 25, 56, 14, 8)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(249, 119, 184, 148, 194, 168, 136, 217)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(177, 7, 221, 189, 14, 11, 117, 232)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__17_value),((lean_object*)(((size_t)(53) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(16, 98, 134, 154, 229, 178, 73, 11)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__18_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__19_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__20_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "dact"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__21_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(191, 220, 109, 17, 224, 235, 183, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__23_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__21_value),LEAN_SCALAR_PTR_LITERAL(191, 220, 109, 17, 224, 235, 183, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__24_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__24_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(74, 137, 230, 183, 144, 206, 65, 93)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__25_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__25_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(117, 206, 247, 83, 204, 166, 7, 126)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__26_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value),LEAN_SCALAR_PTR_LITERAL(38, 41, 11, 6, 151, 177, 144, 108)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__27_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value),LEAN_SCALAR_PTR_LITERAL(220, 210, 241, 114, 58, 115, 222, 151)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__28_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value),LEAN_SCALAR_PTR_LITERAL(208, 188, 180, 3, 109, 33, 180, 209)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__29_value),((lean_object*)(((size_t)(1333121681) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(69, 135, 246, 251, 227, 210, 1, 237)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__30_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(214, 94, 0, 26, 11, 32, 114, 207)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__31_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__31_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(170, 104, 198, 230, 174, 15, 24, 25)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__32_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__32_value),((lean_object*)(((size_t)(54) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(179, 210, 85, 101, 127, 169, 201, 66)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__33_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__33_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__34_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__35_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "dl"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__36_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__36_value),LEAN_SCALAR_PTR_LITERAL(51, 69, 94, 51, 60, 38, 191, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__38_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__36_value),LEAN_SCALAR_PTR_LITERAL(51, 69, 94, 51, 60, 38, 191, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__39_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__39_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(198, 244, 12, 141, 254, 92, 7, 88)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__40 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__40_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__40_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(241, 178, 133, 170, 206, 162, 209, 27)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__41 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__41_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value),LEAN_SCALAR_PTR_LITERAL(82, 49, 55, 253, 195, 140, 14, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__42_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value),LEAN_SCALAR_PTR_LITERAL(248, 213, 1, 174, 27, 59, 119, 107)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__43_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__43_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value),LEAN_SCALAR_PTR_LITERAL(196, 214, 172, 247, 67, 125, 122, 102)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__44 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__44_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__44_value),((lean_object*)(((size_t)(1333121681) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(73, 162, 159, 200, 128, 64, 65, 7)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__45 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__45_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__45_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(218, 138, 128, 30, 238, 103, 125, 125)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__46_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__46_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(166, 247, 173, 232, 221, 62, 230, 130)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__47 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__47_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__47_value),((lean_object*)(((size_t)(55) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(176, 66, 160, 76, 154, 217, 45, 70)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__48_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__49 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__49_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__50_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "η"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__51_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__51_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__54_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(192, 17, 190, 173, 88, 190, 17, 35)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__55 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__55_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(199, 64, 135, 92, 12, 140, 110, 247)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__56 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__56_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__56_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value),LEAN_SCALAR_PTR_LITERAL(108, 150, 5, 87, 17, 16, 170, 67)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__57 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__57_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__57_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value),LEAN_SCALAR_PTR_LITERAL(30, 143, 81, 176, 24, 89, 4, 188)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__58 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__58_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__58_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value),LEAN_SCALAR_PTR_LITERAL(186, 217, 134, 106, 189, 212, 121, 52)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__59 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__59_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__59_value),((lean_object*)(((size_t)(1333121681) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(55, 216, 127, 8, 163, 19, 65, 57)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__60 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__60_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__60_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(124, 171, 106, 113, 203, 90, 238, 197)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__61 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__61_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(72, 241, 69, 100, 14, 172, 216, 75)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__62 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__62_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__62_value),((lean_object*)(((size_t)(57) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(74, 107, 250, 237, 147, 255, 175, 220)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__63_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__63_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__64 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__64_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__64_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__65 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__65_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "γ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__66 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__66_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__66_value),LEAN_SCALAR_PTR_LITERAL(87, 187, 15, 74, 86, 164, 229, 138)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__68 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__68_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__66_value),LEAN_SCALAR_PTR_LITERAL(87, 187, 15, 74, 86, 164, 229, 138)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__69 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__69_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__69_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(18, 95, 227, 87, 216, 137, 104, 144)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__70 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__70_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__70_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(45, 189, 154, 245, 98, 126, 144, 52)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__71 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__71_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__71_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value),LEAN_SCALAR_PTR_LITERAL(14, 172, 159, 15, 78, 208, 20, 152)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__72 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__72_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__72_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value),LEAN_SCALAR_PTR_LITERAL(148, 188, 91, 198, 44, 117, 186, 12)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__73 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__73_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__73_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value),LEAN_SCALAR_PTR_LITERAL(184, 140, 184, 99, 118, 78, 65, 127)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__74 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__74_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__74_value),((lean_object*)(((size_t)(1333121681) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(13, 140, 107, 55, 238, 120, 143, 211)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__75 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__75_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__75_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(238, 153, 4, 18, 12, 225, 201, 65)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__76 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__76_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__76_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(66, 174, 114, 30, 8, 101, 33, 7)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__77 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__77_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__77_value),((lean_object*)(((size_t)(58) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(166, 214, 99, 210, 15, 207, 217, 215)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__78 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__78_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__79 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__79_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__79_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__80 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__80_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "T"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__81 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__81_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__81_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__83 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__83_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__81_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__84 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__84_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__85_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__84_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(162, 71, 28, 251, 248, 83, 241, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__85 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__85_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__85_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(189, 99, 143, 131, 138, 134, 223, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__86 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__86_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__86_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value),LEAN_SCALAR_PTR_LITERAL(62, 235, 252, 79, 114, 232, 46, 200)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__87 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__87_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__87_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value),LEAN_SCALAR_PTR_LITERAL(132, 9, 127, 76, 230, 78, 79, 128)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__88 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__88_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__89_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__88_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value),LEAN_SCALAR_PTR_LITERAL(104, 130, 49, 191, 251, 142, 28, 222)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__89 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__89_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__89_value),((lean_object*)(((size_t)(1333121681) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(125, 15, 22, 74, 197, 255, 101, 142)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__90 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__90_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__90_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(62, 30, 94, 29, 100, 179, 118, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__91 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__91_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__91_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(178, 66, 105, 126, 126, 194, 220, 125)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__92 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__92_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__92_value),((lean_object*)(((size_t)(59) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(185, 56, 95, 9, 206, 167, 72, 41)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__93 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__93_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__94_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__93_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__94 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__94_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__95_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__94_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__95 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__95_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__96_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Ws"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__96 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__96_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__98_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__96_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__98 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__98_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__99_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__96_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__99 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__99_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__100_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__99_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(42, 162, 67, 86, 101, 208, 39, 109)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__100 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__100_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__101_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__100_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(149, 195, 174, 153, 170, 178, 181, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__101 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__101_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__102_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__101_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__4_value),LEAN_SCALAR_PTR_LITERAL(134, 74, 193, 79, 195, 154, 222, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__102 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__102_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__103_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__102_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__6_value),LEAN_SCALAR_PTR_LITERAL(188, 201, 170, 236, 113, 126, 49, 170)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__103 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__103_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__104_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__103_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__8_value),LEAN_SCALAR_PTR_LITERAL(176, 65, 178, 45, 235, 254, 33, 251)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__104 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__104_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__105_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__104_value),((lean_object*)(((size_t)(1333121681) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(101, 64, 56, 204, 181, 210, 116, 240)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__105 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__105_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__106_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__105_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(54, 85, 101, 145, 211, 73, 246, 201)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__106 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__106_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__107_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__106_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(10, 207, 222, 19, 157, 247, 122, 35)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__107 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__107_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__108_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__107_value),((lean_object*)(((size_t)(61) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(29, 194, 88, 148, 12, 252, 115, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__108 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__108_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__109_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__108_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__109 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__109_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__110_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__109_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__110 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__110_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__RwN__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__RwN__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termMo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__0_value),LEAN_SCALAR_PTR_LITERAL(80, 127, 107, 196, 89, 247, 36, 107)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Mo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "MoN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(126, 200, 238, 153, 3, 195, 101, 169)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__14_value),LEAN_SCALAR_PTR_LITERAL(203, 16, 55, 144, 160, 53, 72, 161)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(174, 211, 193, 68, 102, 57, 2, 14)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__MoN__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__MoN__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termSt"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__0_value),LEAN_SCALAR_PTR_LITERAL(74, 131, 39, 19, 91, 169, 145, 127)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "St"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "stateN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(116, 136, 160, 61, 245, 73, 171, 61)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__14_value),LEAN_SCALAR_PTR_LITERAL(203, 16, 55, 144, 160, 53, 72, 161)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(100, 130, 151, 193, 59, 139, 101, 145)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__4_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__6_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__7_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__stateN__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__stateN__1___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__6(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_57_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__5));
v___x_58_ = l_String_toRawSubstring_x27(v___x_57_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__14(void){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; 
v___x_76_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__13));
v___x_77_ = l_String_toRawSubstring_x27(v___x_76_);
return v___x_77_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1(lean_object* v_x_119_, lean_object* v_a_120_, lean_object* v_a_121_){
_start:
{
lean_object* v___x_122_; uint8_t v___x_123_; 
v___x_122_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17));
v___x_123_ = l_Lean_Syntax_isOfKind(v_x_119_, v___x_122_);
if (v___x_123_ == 0)
{
lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_124_ = lean_box(1);
v___x_125_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_125_, 0, v___x_124_);
lean_ctor_set(v___x_125_, 1, v_a_121_);
return v___x_125_;
}
else
{
lean_object* v_quotContext_126_; lean_object* v_currMacroScope_127_; lean_object* v_ref_128_; uint8_t v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; 
v_quotContext_126_ = lean_ctor_get(v_a_120_, 1);
v_currMacroScope_127_ = lean_ctor_get(v_a_120_, 2);
v_ref_128_ = lean_ctor_get(v_a_120_, 5);
v___x_129_ = 0;
v___x_130_ = l_Lean_SourceInfo_fromRef(v_ref_128_, v___x_129_);
v___x_131_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4));
v___x_132_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__6);
v___x_133_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__7));
lean_inc_n(v_currMacroScope_127_, 2);
lean_inc_n(v_quotContext_126_, 2);
v___x_134_ = l_Lean_addMacroScope(v_quotContext_126_, v___x_133_, v_currMacroScope_127_);
v___x_135_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__10));
lean_inc_n(v___x_130_, 3);
v___x_136_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_136_, 0, v___x_130_);
lean_ctor_set(v___x_136_, 1, v___x_132_);
lean_ctor_set(v___x_136_, 2, v___x_134_);
lean_ctor_set(v___x_136_, 3, v___x_135_);
v___x_137_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__12));
v___x_138_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__14);
v___x_139_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__15));
v___x_140_ = l_Lean_addMacroScope(v_quotContext_126_, v___x_139_, v_currMacroScope_127_);
v___x_141_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__30));
v___x_142_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_142_, 0, v___x_130_);
lean_ctor_set(v___x_142_, 1, v___x_138_);
lean_ctor_set(v___x_142_, 2, v___x_140_);
lean_ctor_set(v___x_142_, 3, v___x_141_);
v___x_143_ = l_Lean_Syntax_node1(v___x_130_, v___x_137_, v___x_142_);
v___x_144_ = l_Lean_Syntax_node2(v___x_130_, v___x_131_, v___x_136_, v___x_143_);
v___x_145_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_145_, 0, v___x_144_);
lean_ctor_set(v___x_145_, 1, v_a_121_);
return v___x_145_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___boxed(lean_object* v_x_146_, lean_object* v_a_147_, lean_object* v_a_148_){
_start:
{
lean_object* v_res_149_; 
v_res_149_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1(v_x_146_, v_a_147_, v_a_148_);
lean_dec_ref(v_a_147_);
return v_res_149_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1(lean_object* v_x_153_, lean_object* v_a_154_, lean_object* v_a_155_){
_start:
{
lean_object* v___x_156_; uint8_t v___x_157_; 
v___x_156_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4));
lean_inc(v_x_153_);
v___x_157_ = l_Lean_Syntax_isOfKind(v_x_153_, v___x_156_);
if (v___x_157_ == 0)
{
lean_object* v___x_158_; lean_object* v___x_159_; 
lean_dec(v_x_153_);
v___x_158_ = lean_box(0);
v___x_159_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_159_, 0, v___x_158_);
lean_ctor_set(v___x_159_, 1, v_a_155_);
return v___x_159_;
}
else
{
lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; uint8_t v___x_163_; 
v___x_160_ = lean_unsigned_to_nat(0u);
v___x_161_ = l_Lean_Syntax_getArg(v_x_153_, v___x_160_);
v___x_162_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__1));
lean_inc(v___x_161_);
v___x_163_ = l_Lean_Syntax_isOfKind(v___x_161_, v___x_162_);
if (v___x_163_ == 0)
{
lean_object* v___x_164_; lean_object* v___x_165_; 
lean_dec(v___x_161_);
lean_dec(v_x_153_);
v___x_164_ = lean_box(0);
v___x_165_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_165_, 0, v___x_164_);
lean_ctor_set(v___x_165_, 1, v_a_155_);
return v___x_165_;
}
else
{
lean_object* v___x_166_; lean_object* v___x_167_; uint8_t v___x_168_; 
v___x_166_ = lean_unsigned_to_nat(1u);
v___x_167_ = l_Lean_Syntax_getArg(v_x_153_, v___x_166_);
lean_dec(v_x_153_);
lean_inc(v___x_167_);
v___x_168_ = l_Lean_Syntax_matchesNull(v___x_167_, v___x_166_);
if (v___x_168_ == 0)
{
lean_object* v___x_169_; lean_object* v___x_170_; 
lean_dec(v___x_167_);
lean_dec(v___x_161_);
v___x_169_ = lean_box(0);
v___x_170_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_170_, 0, v___x_169_);
lean_ctor_set(v___x_170_, 1, v_a_155_);
return v___x_170_;
}
else
{
lean_object* v___x_171_; lean_object* v___x_172_; uint8_t v___x_173_; 
v___x_171_ = l_Lean_Syntax_getArg(v___x_167_, v___x_160_);
lean_dec(v___x_167_);
v___x_172_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__15));
v___x_173_ = l_Lean_Syntax_matchesIdent(v___x_171_, v___x_172_);
lean_dec(v___x_171_);
if (v___x_173_ == 0)
{
lean_object* v___x_174_; lean_object* v___x_175_; 
lean_dec(v___x_161_);
v___x_174_ = lean_box(0);
v___x_175_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_175_, 0, v___x_174_);
lean_ctor_set(v___x_175_, 1, v_a_155_);
return v___x_175_;
}
else
{
lean_object* v_ref_176_; uint8_t v___x_177_; lean_object* v___x_178_; lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; lean_object* v___x_183_; 
v_ref_176_ = l_Lean_replaceRef(v___x_161_, v_a_154_);
lean_dec(v___x_161_);
v___x_177_ = 0;
v___x_178_ = l_Lean_SourceInfo_fromRef(v_ref_176_, v___x_177_);
lean_dec(v_ref_176_);
v___x_179_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17));
v___x_180_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__18));
lean_inc(v___x_178_);
v___x_181_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_181_, 0, v___x_178_);
lean_ctor_set(v___x_181_, 1, v___x_180_);
v___x_182_ = l_Lean_Syntax_node1(v___x_178_, v___x_179_, v___x_181_);
v___x_183_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_183_, 0, v___x_182_);
lean_ctor_set(v___x_183_, 1, v_a_155_);
return v___x_183_;
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___boxed(lean_object* v_x_184_, lean_object* v_a_185_, lean_object* v_a_186_){
_start:
{
lean_object* v_res_187_; 
v_res_187_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1(v_x_184_, v_a_185_, v_a_186_);
lean_dec(v_a_185_);
return v_res_187_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__1(void){
_start:
{
lean_object* v___x_201_; lean_object* v___x_202_; 
v___x_201_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__0));
v___x_202_ = l_String_toRawSubstring_x27(v___x_201_);
return v___x_202_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7(void){
_start:
{
lean_object* v___x_217_; lean_object* v___x_218_; 
v___x_217_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__6));
v___x_218_ = l_String_toRawSubstring_x27(v___x_217_);
return v___x_218_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22(void){
_start:
{
lean_object* v___x_258_; lean_object* v___x_259_; 
v___x_258_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__21));
v___x_259_ = l_String_toRawSubstring_x27(v___x_258_);
return v___x_259_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37(void){
_start:
{
lean_object* v___x_299_; lean_object* v___x_300_; 
v___x_299_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__36));
v___x_300_ = l_String_toRawSubstring_x27(v___x_299_);
return v___x_300_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52(void){
_start:
{
lean_object* v___x_340_; lean_object* v___x_341_; 
v___x_340_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__51));
v___x_341_ = l_String_toRawSubstring_x27(v___x_340_);
return v___x_341_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67(void){
_start:
{
lean_object* v___x_381_; lean_object* v___x_382_; 
v___x_381_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__66));
v___x_382_ = l_String_toRawSubstring_x27(v___x_381_);
return v___x_382_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82(void){
_start:
{
lean_object* v___x_422_; lean_object* v___x_423_; 
v___x_422_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__81));
v___x_423_ = l_String_toRawSubstring_x27(v___x_422_);
return v___x_423_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97(void){
_start:
{
lean_object* v___x_463_; lean_object* v___x_464_; 
v___x_463_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__96));
v___x_464_ = l_String_toRawSubstring_x27(v___x_463_);
return v___x_464_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1(lean_object* v_x_503_, lean_object* v_a_504_, lean_object* v_a_505_){
_start:
{
lean_object* v___x_506_; uint8_t v___x_507_; 
v___x_506_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__1));
v___x_507_ = l_Lean_Syntax_isOfKind(v_x_503_, v___x_506_);
if (v___x_507_ == 0)
{
lean_object* v___x_508_; lean_object* v___x_509_; 
v___x_508_ = lean_box(1);
v___x_509_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_509_, 0, v___x_508_);
lean_ctor_set(v___x_509_, 1, v_a_505_);
return v___x_509_;
}
else
{
lean_object* v_quotContext_510_; lean_object* v_currMacroScope_511_; lean_object* v_ref_512_; uint8_t v___x_513_; lean_object* v___x_514_; lean_object* v___x_515_; lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; lean_object* v___x_519_; lean_object* v___x_520_; lean_object* v___x_521_; lean_object* v___x_522_; lean_object* v___x_523_; lean_object* v___x_524_; lean_object* v___x_525_; lean_object* v___x_526_; lean_object* v___x_527_; lean_object* v___x_528_; lean_object* v___x_529_; lean_object* v___x_530_; lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; lean_object* v___x_534_; lean_object* v___x_535_; lean_object* v___x_536_; lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; lean_object* v___x_540_; lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_544_; lean_object* v___x_545_; lean_object* v___x_546_; lean_object* v___x_547_; lean_object* v___x_548_; lean_object* v___x_549_; lean_object* v___x_550_; lean_object* v___x_551_; lean_object* v___x_552_; lean_object* v___x_553_; lean_object* v___x_554_; lean_object* v___x_555_; lean_object* v___x_556_; lean_object* v___x_557_; lean_object* v___x_558_; lean_object* v___x_559_; lean_object* v___x_560_; lean_object* v___x_561_; lean_object* v___x_562_; lean_object* v___x_563_; 
v_quotContext_510_ = lean_ctor_get(v_a_504_, 1);
v_currMacroScope_511_ = lean_ctor_get(v_a_504_, 2);
v_ref_512_ = lean_ctor_get(v_a_504_, 5);
v___x_513_ = 0;
v___x_514_ = l_Lean_SourceInfo_fromRef(v_ref_512_, v___x_513_);
v___x_515_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4));
v___x_516_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__1);
v___x_517_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__2));
lean_inc_n(v_currMacroScope_511_, 8);
lean_inc_n(v_quotContext_510_, 8);
v___x_518_ = l_Lean_addMacroScope(v_quotContext_510_, v___x_517_, v_currMacroScope_511_);
v___x_519_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__5));
lean_inc_n(v___x_514_, 11);
v___x_520_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_520_, 0, v___x_514_);
lean_ctor_set(v___x_520_, 1, v___x_516_);
lean_ctor_set(v___x_520_, 2, v___x_518_);
lean_ctor_set(v___x_520_, 3, v___x_519_);
v___x_521_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__12));
v___x_522_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7);
v___x_523_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__8));
v___x_524_ = l_Lean_addMacroScope(v_quotContext_510_, v___x_523_, v_currMacroScope_511_);
v___x_525_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__20));
v___x_526_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_526_, 0, v___x_514_);
lean_ctor_set(v___x_526_, 1, v___x_522_);
lean_ctor_set(v___x_526_, 2, v___x_524_);
lean_ctor_set(v___x_526_, 3, v___x_525_);
v___x_527_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22);
v___x_528_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__23));
v___x_529_ = l_Lean_addMacroScope(v_quotContext_510_, v___x_528_, v_currMacroScope_511_);
v___x_530_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__35));
v___x_531_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_531_, 0, v___x_514_);
lean_ctor_set(v___x_531_, 1, v___x_527_);
lean_ctor_set(v___x_531_, 2, v___x_529_);
lean_ctor_set(v___x_531_, 3, v___x_530_);
v___x_532_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37);
v___x_533_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__38));
v___x_534_ = l_Lean_addMacroScope(v_quotContext_510_, v___x_533_, v_currMacroScope_511_);
v___x_535_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__50));
v___x_536_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_536_, 0, v___x_514_);
lean_ctor_set(v___x_536_, 1, v___x_532_);
lean_ctor_set(v___x_536_, 2, v___x_534_);
lean_ctor_set(v___x_536_, 3, v___x_535_);
v___x_537_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17));
v___x_538_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__18));
v___x_539_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_539_, 0, v___x_514_);
lean_ctor_set(v___x_539_, 1, v___x_538_);
v___x_540_ = l_Lean_Syntax_node1(v___x_514_, v___x_537_, v___x_539_);
v___x_541_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52);
v___x_542_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__53));
v___x_543_ = l_Lean_addMacroScope(v_quotContext_510_, v___x_542_, v_currMacroScope_511_);
v___x_544_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__65));
v___x_545_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_545_, 0, v___x_514_);
lean_ctor_set(v___x_545_, 1, v___x_541_);
lean_ctor_set(v___x_545_, 2, v___x_543_);
lean_ctor_set(v___x_545_, 3, v___x_544_);
v___x_546_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67);
v___x_547_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__68));
v___x_548_ = l_Lean_addMacroScope(v_quotContext_510_, v___x_547_, v_currMacroScope_511_);
v___x_549_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__80));
v___x_550_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_550_, 0, v___x_514_);
lean_ctor_set(v___x_550_, 1, v___x_546_);
lean_ctor_set(v___x_550_, 2, v___x_548_);
lean_ctor_set(v___x_550_, 3, v___x_549_);
v___x_551_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82);
v___x_552_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__83));
v___x_553_ = l_Lean_addMacroScope(v_quotContext_510_, v___x_552_, v_currMacroScope_511_);
v___x_554_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__95));
v___x_555_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_555_, 0, v___x_514_);
lean_ctor_set(v___x_555_, 1, v___x_551_);
lean_ctor_set(v___x_555_, 2, v___x_553_);
lean_ctor_set(v___x_555_, 3, v___x_554_);
v___x_556_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97);
v___x_557_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__98));
v___x_558_ = l_Lean_addMacroScope(v_quotContext_510_, v___x_557_, v_currMacroScope_511_);
v___x_559_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__110));
v___x_560_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_560_, 0, v___x_514_);
lean_ctor_set(v___x_560_, 1, v___x_556_);
lean_ctor_set(v___x_560_, 2, v___x_558_);
lean_ctor_set(v___x_560_, 3, v___x_559_);
v___x_561_ = l_Lean_Syntax_node8(v___x_514_, v___x_521_, v___x_526_, v___x_531_, v___x_536_, v___x_540_, v___x_545_, v___x_550_, v___x_555_, v___x_560_);
v___x_562_ = l_Lean_Syntax_node2(v___x_514_, v___x_515_, v___x_520_, v___x_561_);
v___x_563_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_563_, 0, v___x_562_);
lean_ctor_set(v___x_563_, 1, v_a_505_);
return v___x_563_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___boxed(lean_object* v_x_564_, lean_object* v_a_565_, lean_object* v_a_566_){
_start:
{
lean_object* v_res_567_; 
v_res_567_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1(v_x_564_, v_a_565_, v_a_566_);
lean_dec_ref(v_a_565_);
return v_res_567_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__RwN__1(lean_object* v_x_568_, lean_object* v_a_569_, lean_object* v_a_570_){
_start:
{
lean_object* v___x_571_; uint8_t v___x_572_; 
v___x_571_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4));
lean_inc(v_x_568_);
v___x_572_ = l_Lean_Syntax_isOfKind(v_x_568_, v___x_571_);
if (v___x_572_ == 0)
{
lean_object* v___x_573_; lean_object* v___x_574_; 
lean_dec(v_x_568_);
v___x_573_ = lean_box(0);
v___x_574_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_574_, 0, v___x_573_);
lean_ctor_set(v___x_574_, 1, v_a_570_);
return v___x_574_;
}
else
{
lean_object* v___x_575_; lean_object* v___x_576_; lean_object* v___x_577_; uint8_t v___x_578_; 
v___x_575_ = lean_unsigned_to_nat(0u);
v___x_576_ = l_Lean_Syntax_getArg(v_x_568_, v___x_575_);
v___x_577_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__1));
lean_inc(v___x_576_);
v___x_578_ = l_Lean_Syntax_isOfKind(v___x_576_, v___x_577_);
if (v___x_578_ == 0)
{
lean_object* v___x_579_; lean_object* v___x_580_; 
lean_dec(v___x_576_);
lean_dec(v_x_568_);
v___x_579_ = lean_box(0);
v___x_580_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_580_, 0, v___x_579_);
lean_ctor_set(v___x_580_, 1, v_a_570_);
return v___x_580_;
}
else
{
lean_object* v___x_581_; lean_object* v___x_582_; lean_object* v___x_583_; uint8_t v___x_584_; 
v___x_581_ = lean_unsigned_to_nat(1u);
v___x_582_ = l_Lean_Syntax_getArg(v_x_568_, v___x_581_);
lean_dec(v_x_568_);
v___x_583_ = lean_unsigned_to_nat(8u);
lean_inc(v___x_582_);
v___x_584_ = l_Lean_Syntax_matchesNull(v___x_582_, v___x_583_);
if (v___x_584_ == 0)
{
lean_object* v___x_585_; lean_object* v___x_586_; 
lean_dec(v___x_582_);
lean_dec(v___x_576_);
v___x_585_ = lean_box(0);
v___x_586_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_586_, 0, v___x_585_);
lean_ctor_set(v___x_586_, 1, v_a_570_);
return v___x_586_;
}
else
{
lean_object* v___x_587_; lean_object* v___x_588_; uint8_t v___x_589_; 
v___x_587_ = l_Lean_Syntax_getArg(v___x_582_, v___x_575_);
v___x_588_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__8));
v___x_589_ = l_Lean_Syntax_matchesIdent(v___x_587_, v___x_588_);
lean_dec(v___x_587_);
if (v___x_589_ == 0)
{
lean_object* v___x_590_; lean_object* v___x_591_; 
lean_dec(v___x_582_);
lean_dec(v___x_576_);
v___x_590_ = lean_box(0);
v___x_591_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_591_, 0, v___x_590_);
lean_ctor_set(v___x_591_, 1, v_a_570_);
return v___x_591_;
}
else
{
lean_object* v___x_592_; lean_object* v___x_593_; uint8_t v___x_594_; 
v___x_592_ = l_Lean_Syntax_getArg(v___x_582_, v___x_581_);
v___x_593_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__23));
v___x_594_ = l_Lean_Syntax_matchesIdent(v___x_592_, v___x_593_);
lean_dec(v___x_592_);
if (v___x_594_ == 0)
{
lean_object* v___x_595_; lean_object* v___x_596_; 
lean_dec(v___x_582_);
lean_dec(v___x_576_);
v___x_595_ = lean_box(0);
v___x_596_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_596_, 0, v___x_595_);
lean_ctor_set(v___x_596_, 1, v_a_570_);
return v___x_596_;
}
else
{
lean_object* v___x_597_; lean_object* v___x_598_; lean_object* v___x_599_; uint8_t v___x_600_; 
v___x_597_ = lean_unsigned_to_nat(2u);
v___x_598_ = l_Lean_Syntax_getArg(v___x_582_, v___x_597_);
v___x_599_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__38));
v___x_600_ = l_Lean_Syntax_matchesIdent(v___x_598_, v___x_599_);
lean_dec(v___x_598_);
if (v___x_600_ == 0)
{
lean_object* v___x_601_; lean_object* v___x_602_; 
lean_dec(v___x_582_);
lean_dec(v___x_576_);
v___x_601_ = lean_box(0);
v___x_602_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_602_, 0, v___x_601_);
lean_ctor_set(v___x_602_, 1, v_a_570_);
return v___x_602_;
}
else
{
lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; uint8_t v___x_606_; 
v___x_603_ = lean_unsigned_to_nat(3u);
v___x_604_ = l_Lean_Syntax_getArg(v___x_582_, v___x_603_);
v___x_605_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17));
v___x_606_ = l_Lean_Syntax_isOfKind(v___x_604_, v___x_605_);
if (v___x_606_ == 0)
{
lean_object* v___x_607_; lean_object* v___x_608_; 
lean_dec(v___x_582_);
lean_dec(v___x_576_);
v___x_607_ = lean_box(0);
v___x_608_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_608_, 0, v___x_607_);
lean_ctor_set(v___x_608_, 1, v_a_570_);
return v___x_608_;
}
else
{
lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; uint8_t v___x_612_; 
v___x_609_ = lean_unsigned_to_nat(4u);
v___x_610_ = l_Lean_Syntax_getArg(v___x_582_, v___x_609_);
v___x_611_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__53));
v___x_612_ = l_Lean_Syntax_matchesIdent(v___x_610_, v___x_611_);
lean_dec(v___x_610_);
if (v___x_612_ == 0)
{
lean_object* v___x_613_; lean_object* v___x_614_; 
lean_dec(v___x_582_);
lean_dec(v___x_576_);
v___x_613_ = lean_box(0);
v___x_614_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_614_, 0, v___x_613_);
lean_ctor_set(v___x_614_, 1, v_a_570_);
return v___x_614_;
}
else
{
lean_object* v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; uint8_t v___x_618_; 
v___x_615_ = lean_unsigned_to_nat(5u);
v___x_616_ = l_Lean_Syntax_getArg(v___x_582_, v___x_615_);
v___x_617_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__68));
v___x_618_ = l_Lean_Syntax_matchesIdent(v___x_616_, v___x_617_);
lean_dec(v___x_616_);
if (v___x_618_ == 0)
{
lean_object* v___x_619_; lean_object* v___x_620_; 
lean_dec(v___x_582_);
lean_dec(v___x_576_);
v___x_619_ = lean_box(0);
v___x_620_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_620_, 0, v___x_619_);
lean_ctor_set(v___x_620_, 1, v_a_570_);
return v___x_620_;
}
else
{
lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; uint8_t v___x_624_; 
v___x_621_ = lean_unsigned_to_nat(6u);
v___x_622_ = l_Lean_Syntax_getArg(v___x_582_, v___x_621_);
v___x_623_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__83));
v___x_624_ = l_Lean_Syntax_matchesIdent(v___x_622_, v___x_623_);
lean_dec(v___x_622_);
if (v___x_624_ == 0)
{
lean_object* v___x_625_; lean_object* v___x_626_; 
lean_dec(v___x_582_);
lean_dec(v___x_576_);
v___x_625_ = lean_box(0);
v___x_626_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_626_, 0, v___x_625_);
lean_ctor_set(v___x_626_, 1, v_a_570_);
return v___x_626_;
}
else
{
lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; uint8_t v___x_630_; 
v___x_627_ = lean_unsigned_to_nat(7u);
v___x_628_ = l_Lean_Syntax_getArg(v___x_582_, v___x_627_);
lean_dec(v___x_582_);
v___x_629_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__98));
v___x_630_ = l_Lean_Syntax_matchesIdent(v___x_628_, v___x_629_);
lean_dec(v___x_628_);
if (v___x_630_ == 0)
{
lean_object* v___x_631_; lean_object* v___x_632_; 
lean_dec(v___x_576_);
v___x_631_ = lean_box(0);
v___x_632_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_632_, 0, v___x_631_);
lean_ctor_set(v___x_632_, 1, v_a_570_);
return v___x_632_;
}
else
{
lean_object* v_ref_633_; uint8_t v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; 
v_ref_633_ = l_Lean_replaceRef(v___x_576_, v_a_569_);
lean_dec(v___x_576_);
v___x_634_ = 0;
v___x_635_ = l_Lean_SourceInfo_fromRef(v_ref_633_, v___x_634_);
lean_dec(v_ref_633_);
v___x_636_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__1));
v___x_637_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termRw___closed__2));
lean_inc(v___x_635_);
v___x_638_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_638_, 0, v___x_635_);
lean_ctor_set(v___x_638_, 1, v___x_637_);
v___x_639_ = l_Lean_Syntax_node1(v___x_635_, v___x_636_, v___x_638_);
v___x_640_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_640_, 0, v___x_639_);
lean_ctor_set(v___x_640_, 1, v_a_570_);
return v___x_640_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__RwN__1___boxed(lean_object* v_x_641_, lean_object* v_a_642_, lean_object* v_a_643_){
_start:
{
lean_object* v_res_644_; 
v_res_644_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__RwN__1(v_x_641_, v_a_642_, v_a_643_);
lean_dec(v_a_642_);
return v_res_644_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__1(void){
_start:
{
lean_object* v___x_658_; lean_object* v___x_659_; 
v___x_658_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__0));
v___x_659_ = l_String_toRawSubstring_x27(v___x_658_);
return v___x_659_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1(lean_object* v_x_673_, lean_object* v_a_674_, lean_object* v_a_675_){
_start:
{
lean_object* v___x_676_; uint8_t v___x_677_; 
v___x_676_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__1));
v___x_677_ = l_Lean_Syntax_isOfKind(v_x_673_, v___x_676_);
if (v___x_677_ == 0)
{
lean_object* v___x_678_; lean_object* v___x_679_; 
v___x_678_ = lean_box(1);
v___x_679_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_679_, 0, v___x_678_);
lean_ctor_set(v___x_679_, 1, v_a_675_);
return v___x_679_;
}
else
{
lean_object* v_quotContext_680_; lean_object* v_currMacroScope_681_; lean_object* v_ref_682_; uint8_t v___x_683_; lean_object* v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; lean_object* v___x_694_; lean_object* v___x_695_; lean_object* v___x_696_; lean_object* v___x_697_; lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; lean_object* v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v___x_724_; lean_object* v___x_725_; lean_object* v___x_726_; lean_object* v___x_727_; lean_object* v___x_728_; lean_object* v___x_729_; lean_object* v___x_730_; lean_object* v___x_731_; lean_object* v___x_732_; lean_object* v___x_733_; 
v_quotContext_680_ = lean_ctor_get(v_a_674_, 1);
v_currMacroScope_681_ = lean_ctor_get(v_a_674_, 2);
v_ref_682_ = lean_ctor_get(v_a_674_, 5);
v___x_683_ = 0;
v___x_684_ = l_Lean_SourceInfo_fromRef(v_ref_682_, v___x_683_);
v___x_685_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4));
v___x_686_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__1);
v___x_687_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__2));
lean_inc_n(v_currMacroScope_681_, 8);
lean_inc_n(v_quotContext_680_, 8);
v___x_688_ = l_Lean_addMacroScope(v_quotContext_680_, v___x_687_, v_currMacroScope_681_);
v___x_689_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___closed__5));
lean_inc_n(v___x_684_, 11);
v___x_690_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_690_, 0, v___x_684_);
lean_ctor_set(v___x_690_, 1, v___x_686_);
lean_ctor_set(v___x_690_, 2, v___x_688_);
lean_ctor_set(v___x_690_, 3, v___x_689_);
v___x_691_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__12));
v___x_692_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7);
v___x_693_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__8));
v___x_694_ = l_Lean_addMacroScope(v_quotContext_680_, v___x_693_, v_currMacroScope_681_);
v___x_695_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__20));
v___x_696_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_696_, 0, v___x_684_);
lean_ctor_set(v___x_696_, 1, v___x_692_);
lean_ctor_set(v___x_696_, 2, v___x_694_);
lean_ctor_set(v___x_696_, 3, v___x_695_);
v___x_697_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22);
v___x_698_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__23));
v___x_699_ = l_Lean_addMacroScope(v_quotContext_680_, v___x_698_, v_currMacroScope_681_);
v___x_700_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__35));
v___x_701_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_701_, 0, v___x_684_);
lean_ctor_set(v___x_701_, 1, v___x_697_);
lean_ctor_set(v___x_701_, 2, v___x_699_);
lean_ctor_set(v___x_701_, 3, v___x_700_);
v___x_702_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37);
v___x_703_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__38));
v___x_704_ = l_Lean_addMacroScope(v_quotContext_680_, v___x_703_, v_currMacroScope_681_);
v___x_705_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__50));
v___x_706_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_706_, 0, v___x_684_);
lean_ctor_set(v___x_706_, 1, v___x_702_);
lean_ctor_set(v___x_706_, 2, v___x_704_);
lean_ctor_set(v___x_706_, 3, v___x_705_);
v___x_707_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17));
v___x_708_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__18));
v___x_709_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_709_, 0, v___x_684_);
lean_ctor_set(v___x_709_, 1, v___x_708_);
v___x_710_ = l_Lean_Syntax_node1(v___x_684_, v___x_707_, v___x_709_);
v___x_711_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52);
v___x_712_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__53));
v___x_713_ = l_Lean_addMacroScope(v_quotContext_680_, v___x_712_, v_currMacroScope_681_);
v___x_714_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__65));
v___x_715_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_715_, 0, v___x_684_);
lean_ctor_set(v___x_715_, 1, v___x_711_);
lean_ctor_set(v___x_715_, 2, v___x_713_);
lean_ctor_set(v___x_715_, 3, v___x_714_);
v___x_716_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67);
v___x_717_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__68));
v___x_718_ = l_Lean_addMacroScope(v_quotContext_680_, v___x_717_, v_currMacroScope_681_);
v___x_719_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__80));
v___x_720_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_720_, 0, v___x_684_);
lean_ctor_set(v___x_720_, 1, v___x_716_);
lean_ctor_set(v___x_720_, 2, v___x_718_);
lean_ctor_set(v___x_720_, 3, v___x_719_);
v___x_721_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82);
v___x_722_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__83));
v___x_723_ = l_Lean_addMacroScope(v_quotContext_680_, v___x_722_, v_currMacroScope_681_);
v___x_724_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__95));
v___x_725_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_725_, 0, v___x_684_);
lean_ctor_set(v___x_725_, 1, v___x_721_);
lean_ctor_set(v___x_725_, 2, v___x_723_);
lean_ctor_set(v___x_725_, 3, v___x_724_);
v___x_726_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97);
v___x_727_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__98));
v___x_728_ = l_Lean_addMacroScope(v_quotContext_680_, v___x_727_, v_currMacroScope_681_);
v___x_729_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__110));
v___x_730_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_730_, 0, v___x_684_);
lean_ctor_set(v___x_730_, 1, v___x_726_);
lean_ctor_set(v___x_730_, 2, v___x_728_);
lean_ctor_set(v___x_730_, 3, v___x_729_);
v___x_731_ = l_Lean_Syntax_node8(v___x_684_, v___x_691_, v___x_696_, v___x_701_, v___x_706_, v___x_710_, v___x_715_, v___x_720_, v___x_725_, v___x_730_);
v___x_732_ = l_Lean_Syntax_node2(v___x_684_, v___x_685_, v___x_690_, v___x_731_);
v___x_733_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_733_, 0, v___x_732_);
lean_ctor_set(v___x_733_, 1, v_a_675_);
return v___x_733_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1___boxed(lean_object* v_x_734_, lean_object* v_a_735_, lean_object* v_a_736_){
_start:
{
lean_object* v_res_737_; 
v_res_737_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termMo__1(v_x_734_, v_a_735_, v_a_736_);
lean_dec_ref(v_a_735_);
return v_res_737_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__MoN__1(lean_object* v_x_738_, lean_object* v_a_739_, lean_object* v_a_740_){
_start:
{
lean_object* v___x_741_; uint8_t v___x_742_; 
v___x_741_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4));
lean_inc(v_x_738_);
v___x_742_ = l_Lean_Syntax_isOfKind(v_x_738_, v___x_741_);
if (v___x_742_ == 0)
{
lean_object* v___x_743_; lean_object* v___x_744_; 
lean_dec(v_x_738_);
v___x_743_ = lean_box(0);
v___x_744_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_744_, 0, v___x_743_);
lean_ctor_set(v___x_744_, 1, v_a_740_);
return v___x_744_;
}
else
{
lean_object* v___x_745_; lean_object* v___x_746_; lean_object* v___x_747_; uint8_t v___x_748_; 
v___x_745_ = lean_unsigned_to_nat(0u);
v___x_746_ = l_Lean_Syntax_getArg(v_x_738_, v___x_745_);
v___x_747_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__1));
lean_inc(v___x_746_);
v___x_748_ = l_Lean_Syntax_isOfKind(v___x_746_, v___x_747_);
if (v___x_748_ == 0)
{
lean_object* v___x_749_; lean_object* v___x_750_; 
lean_dec(v___x_746_);
lean_dec(v_x_738_);
v___x_749_ = lean_box(0);
v___x_750_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_750_, 0, v___x_749_);
lean_ctor_set(v___x_750_, 1, v_a_740_);
return v___x_750_;
}
else
{
lean_object* v___x_751_; lean_object* v___x_752_; lean_object* v___x_753_; uint8_t v___x_754_; 
v___x_751_ = lean_unsigned_to_nat(1u);
v___x_752_ = l_Lean_Syntax_getArg(v_x_738_, v___x_751_);
lean_dec(v_x_738_);
v___x_753_ = lean_unsigned_to_nat(8u);
lean_inc(v___x_752_);
v___x_754_ = l_Lean_Syntax_matchesNull(v___x_752_, v___x_753_);
if (v___x_754_ == 0)
{
lean_object* v___x_755_; lean_object* v___x_756_; 
lean_dec(v___x_752_);
lean_dec(v___x_746_);
v___x_755_ = lean_box(0);
v___x_756_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_756_, 0, v___x_755_);
lean_ctor_set(v___x_756_, 1, v_a_740_);
return v___x_756_;
}
else
{
lean_object* v___x_757_; lean_object* v___x_758_; uint8_t v___x_759_; 
v___x_757_ = l_Lean_Syntax_getArg(v___x_752_, v___x_745_);
v___x_758_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__8));
v___x_759_ = l_Lean_Syntax_matchesIdent(v___x_757_, v___x_758_);
lean_dec(v___x_757_);
if (v___x_759_ == 0)
{
lean_object* v___x_760_; lean_object* v___x_761_; 
lean_dec(v___x_752_);
lean_dec(v___x_746_);
v___x_760_ = lean_box(0);
v___x_761_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_761_, 0, v___x_760_);
lean_ctor_set(v___x_761_, 1, v_a_740_);
return v___x_761_;
}
else
{
lean_object* v___x_762_; lean_object* v___x_763_; uint8_t v___x_764_; 
v___x_762_ = l_Lean_Syntax_getArg(v___x_752_, v___x_751_);
v___x_763_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__23));
v___x_764_ = l_Lean_Syntax_matchesIdent(v___x_762_, v___x_763_);
lean_dec(v___x_762_);
if (v___x_764_ == 0)
{
lean_object* v___x_765_; lean_object* v___x_766_; 
lean_dec(v___x_752_);
lean_dec(v___x_746_);
v___x_765_ = lean_box(0);
v___x_766_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_766_, 0, v___x_765_);
lean_ctor_set(v___x_766_, 1, v_a_740_);
return v___x_766_;
}
else
{
lean_object* v___x_767_; lean_object* v___x_768_; lean_object* v___x_769_; uint8_t v___x_770_; 
v___x_767_ = lean_unsigned_to_nat(2u);
v___x_768_ = l_Lean_Syntax_getArg(v___x_752_, v___x_767_);
v___x_769_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__38));
v___x_770_ = l_Lean_Syntax_matchesIdent(v___x_768_, v___x_769_);
lean_dec(v___x_768_);
if (v___x_770_ == 0)
{
lean_object* v___x_771_; lean_object* v___x_772_; 
lean_dec(v___x_752_);
lean_dec(v___x_746_);
v___x_771_ = lean_box(0);
v___x_772_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_772_, 0, v___x_771_);
lean_ctor_set(v___x_772_, 1, v_a_740_);
return v___x_772_;
}
else
{
lean_object* v___x_773_; lean_object* v___x_774_; lean_object* v___x_775_; uint8_t v___x_776_; 
v___x_773_ = lean_unsigned_to_nat(3u);
v___x_774_ = l_Lean_Syntax_getArg(v___x_752_, v___x_773_);
v___x_775_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17));
v___x_776_ = l_Lean_Syntax_isOfKind(v___x_774_, v___x_775_);
if (v___x_776_ == 0)
{
lean_object* v___x_777_; lean_object* v___x_778_; 
lean_dec(v___x_752_);
lean_dec(v___x_746_);
v___x_777_ = lean_box(0);
v___x_778_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_778_, 0, v___x_777_);
lean_ctor_set(v___x_778_, 1, v_a_740_);
return v___x_778_;
}
else
{
lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; uint8_t v___x_782_; 
v___x_779_ = lean_unsigned_to_nat(4u);
v___x_780_ = l_Lean_Syntax_getArg(v___x_752_, v___x_779_);
v___x_781_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__53));
v___x_782_ = l_Lean_Syntax_matchesIdent(v___x_780_, v___x_781_);
lean_dec(v___x_780_);
if (v___x_782_ == 0)
{
lean_object* v___x_783_; lean_object* v___x_784_; 
lean_dec(v___x_752_);
lean_dec(v___x_746_);
v___x_783_ = lean_box(0);
v___x_784_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_784_, 0, v___x_783_);
lean_ctor_set(v___x_784_, 1, v_a_740_);
return v___x_784_;
}
else
{
lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_787_; uint8_t v___x_788_; 
v___x_785_ = lean_unsigned_to_nat(5u);
v___x_786_ = l_Lean_Syntax_getArg(v___x_752_, v___x_785_);
v___x_787_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__68));
v___x_788_ = l_Lean_Syntax_matchesIdent(v___x_786_, v___x_787_);
lean_dec(v___x_786_);
if (v___x_788_ == 0)
{
lean_object* v___x_789_; lean_object* v___x_790_; 
lean_dec(v___x_752_);
lean_dec(v___x_746_);
v___x_789_ = lean_box(0);
v___x_790_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_790_, 0, v___x_789_);
lean_ctor_set(v___x_790_, 1, v_a_740_);
return v___x_790_;
}
else
{
lean_object* v___x_791_; lean_object* v___x_792_; lean_object* v___x_793_; uint8_t v___x_794_; 
v___x_791_ = lean_unsigned_to_nat(6u);
v___x_792_ = l_Lean_Syntax_getArg(v___x_752_, v___x_791_);
v___x_793_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__83));
v___x_794_ = l_Lean_Syntax_matchesIdent(v___x_792_, v___x_793_);
lean_dec(v___x_792_);
if (v___x_794_ == 0)
{
lean_object* v___x_795_; lean_object* v___x_796_; 
lean_dec(v___x_752_);
lean_dec(v___x_746_);
v___x_795_ = lean_box(0);
v___x_796_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_796_, 0, v___x_795_);
lean_ctor_set(v___x_796_, 1, v_a_740_);
return v___x_796_;
}
else
{
lean_object* v___x_797_; lean_object* v___x_798_; lean_object* v___x_799_; uint8_t v___x_800_; 
v___x_797_ = lean_unsigned_to_nat(7u);
v___x_798_ = l_Lean_Syntax_getArg(v___x_752_, v___x_797_);
lean_dec(v___x_752_);
v___x_799_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__98));
v___x_800_ = l_Lean_Syntax_matchesIdent(v___x_798_, v___x_799_);
lean_dec(v___x_798_);
if (v___x_800_ == 0)
{
lean_object* v___x_801_; lean_object* v___x_802_; 
lean_dec(v___x_746_);
v___x_801_ = lean_box(0);
v___x_802_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_802_, 0, v___x_801_);
lean_ctor_set(v___x_802_, 1, v_a_740_);
return v___x_802_;
}
else
{
lean_object* v_ref_803_; uint8_t v___x_804_; lean_object* v___x_805_; lean_object* v___x_806_; lean_object* v___x_807_; lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; 
v_ref_803_ = l_Lean_replaceRef(v___x_746_, v_a_739_);
lean_dec(v___x_746_);
v___x_804_ = 0;
v___x_805_ = l_Lean_SourceInfo_fromRef(v_ref_803_, v___x_804_);
lean_dec(v_ref_803_);
v___x_806_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__1));
v___x_807_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termMo___closed__2));
lean_inc(v___x_805_);
v___x_808_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_808_, 0, v___x_805_);
lean_ctor_set(v___x_808_, 1, v___x_807_);
v___x_809_ = l_Lean_Syntax_node1(v___x_805_, v___x_806_, v___x_808_);
v___x_810_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_810_, 0, v___x_809_);
lean_ctor_set(v___x_810_, 1, v_a_740_);
return v___x_810_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__MoN__1___boxed(lean_object* v_x_811_, lean_object* v_a_812_, lean_object* v_a_813_){
_start:
{
lean_object* v_res_814_; 
v_res_814_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__MoN__1(v_x_811_, v_a_812_, v_a_813_);
lean_dec(v_a_812_);
return v_res_814_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__1(void){
_start:
{
lean_object* v___x_828_; lean_object* v___x_829_; 
v___x_828_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__0));
v___x_829_ = l_String_toRawSubstring_x27(v___x_828_);
return v___x_829_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1(lean_object* v_x_848_, lean_object* v_a_849_, lean_object* v_a_850_){
_start:
{
lean_object* v___x_851_; uint8_t v___x_852_; 
v___x_851_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__1));
v___x_852_ = l_Lean_Syntax_isOfKind(v_x_848_, v___x_851_);
if (v___x_852_ == 0)
{
lean_object* v___x_853_; lean_object* v___x_854_; 
v___x_853_ = lean_box(1);
v___x_854_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_854_, 0, v___x_853_);
lean_ctor_set(v___x_854_, 1, v_a_850_);
return v___x_854_;
}
else
{
lean_object* v_quotContext_855_; lean_object* v_currMacroScope_856_; lean_object* v_ref_857_; uint8_t v___x_858_; lean_object* v___x_859_; lean_object* v___x_860_; lean_object* v___x_861_; lean_object* v___x_862_; lean_object* v___x_863_; lean_object* v___x_864_; lean_object* v___x_865_; lean_object* v___x_866_; lean_object* v___x_867_; lean_object* v___x_868_; lean_object* v___x_869_; lean_object* v___x_870_; lean_object* v___x_871_; lean_object* v___x_872_; lean_object* v___x_873_; lean_object* v___x_874_; lean_object* v___x_875_; lean_object* v___x_876_; lean_object* v___x_877_; lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; lean_object* v___x_883_; lean_object* v___x_884_; lean_object* v___x_885_; lean_object* v___x_886_; lean_object* v___x_887_; lean_object* v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; lean_object* v___x_891_; lean_object* v___x_892_; lean_object* v___x_893_; lean_object* v___x_894_; lean_object* v___x_895_; lean_object* v___x_896_; lean_object* v___x_897_; lean_object* v___x_898_; lean_object* v___x_899_; lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; lean_object* v___x_904_; lean_object* v___x_905_; lean_object* v___x_906_; lean_object* v___x_907_; lean_object* v___x_908_; lean_object* v___x_909_; lean_object* v___x_910_; lean_object* v___x_911_; lean_object* v___x_912_; lean_object* v___x_913_; lean_object* v___x_914_; lean_object* v___x_915_; lean_object* v___x_916_; lean_object* v___x_917_; lean_object* v___x_918_; lean_object* v___x_919_; lean_object* v___x_920_; lean_object* v___x_921_; lean_object* v___x_922_; lean_object* v___x_923_; lean_object* v___x_924_; 
v_quotContext_855_ = lean_ctor_get(v_a_849_, 1);
v_currMacroScope_856_ = lean_ctor_get(v_a_849_, 2);
v_ref_857_ = lean_ctor_get(v_a_849_, 5);
v___x_858_ = 0;
v___x_859_ = l_Lean_SourceInfo_fromRef(v_ref_857_, v___x_858_);
v___x_860_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4));
v___x_861_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__1);
v___x_862_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__2));
lean_inc_n(v_currMacroScope_856_, 9);
lean_inc_n(v_quotContext_855_, 9);
v___x_863_ = l_Lean_addMacroScope(v_quotContext_855_, v___x_862_, v_currMacroScope_856_);
v___x_864_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___closed__7));
lean_inc_n(v___x_859_, 12);
v___x_865_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_865_, 0, v___x_859_);
lean_ctor_set(v___x_865_, 1, v___x_861_);
lean_ctor_set(v___x_865_, 2, v___x_863_);
lean_ctor_set(v___x_865_, 3, v___x_864_);
v___x_866_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__12));
v___x_867_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__7);
v___x_868_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__8));
v___x_869_ = l_Lean_addMacroScope(v_quotContext_855_, v___x_868_, v_currMacroScope_856_);
v___x_870_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__20));
v___x_871_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_871_, 0, v___x_859_);
lean_ctor_set(v___x_871_, 1, v___x_867_);
lean_ctor_set(v___x_871_, 2, v___x_869_);
lean_ctor_set(v___x_871_, 3, v___x_870_);
v___x_872_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__22);
v___x_873_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__23));
v___x_874_ = l_Lean_addMacroScope(v_quotContext_855_, v___x_873_, v_currMacroScope_856_);
v___x_875_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__35));
v___x_876_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_876_, 0, v___x_859_);
lean_ctor_set(v___x_876_, 1, v___x_872_);
lean_ctor_set(v___x_876_, 2, v___x_874_);
lean_ctor_set(v___x_876_, 3, v___x_875_);
v___x_877_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__37);
v___x_878_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__38));
v___x_879_ = l_Lean_addMacroScope(v_quotContext_855_, v___x_878_, v_currMacroScope_856_);
v___x_880_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__50));
v___x_881_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_881_, 0, v___x_859_);
lean_ctor_set(v___x_881_, 1, v___x_877_);
lean_ctor_set(v___x_881_, 2, v___x_879_);
lean_ctor_set(v___x_881_, 3, v___x_880_);
v___x_882_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17));
v___x_883_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__18));
v___x_884_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_884_, 0, v___x_859_);
lean_ctor_set(v___x_884_, 1, v___x_883_);
v___x_885_ = l_Lean_Syntax_node1(v___x_859_, v___x_882_, v___x_884_);
v___x_886_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__14);
v___x_887_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__15));
v___x_888_ = l_Lean_addMacroScope(v_quotContext_855_, v___x_887_, v_currMacroScope_856_);
v___x_889_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__30));
v___x_890_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_890_, 0, v___x_859_);
lean_ctor_set(v___x_890_, 1, v___x_886_);
lean_ctor_set(v___x_890_, 2, v___x_888_);
lean_ctor_set(v___x_890_, 3, v___x_889_);
v___x_891_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__52);
v___x_892_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__53));
v___x_893_ = l_Lean_addMacroScope(v_quotContext_855_, v___x_892_, v_currMacroScope_856_);
v___x_894_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__65));
v___x_895_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_895_, 0, v___x_859_);
lean_ctor_set(v___x_895_, 1, v___x_891_);
lean_ctor_set(v___x_895_, 2, v___x_893_);
lean_ctor_set(v___x_895_, 3, v___x_894_);
v___x_896_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__67);
v___x_897_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__68));
v___x_898_ = l_Lean_addMacroScope(v_quotContext_855_, v___x_897_, v_currMacroScope_856_);
v___x_899_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__80));
v___x_900_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_900_, 0, v___x_859_);
lean_ctor_set(v___x_900_, 1, v___x_896_);
lean_ctor_set(v___x_900_, 2, v___x_898_);
lean_ctor_set(v___x_900_, 3, v___x_899_);
v___x_901_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__82);
v___x_902_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__83));
v___x_903_ = l_Lean_addMacroScope(v_quotContext_855_, v___x_902_, v_currMacroScope_856_);
v___x_904_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__95));
v___x_905_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_905_, 0, v___x_859_);
lean_ctor_set(v___x_905_, 1, v___x_901_);
lean_ctor_set(v___x_905_, 2, v___x_903_);
lean_ctor_set(v___x_905_, 3, v___x_904_);
v___x_906_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97, &lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__97);
v___x_907_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__98));
v___x_908_ = l_Lean_addMacroScope(v_quotContext_855_, v___x_907_, v_currMacroScope_856_);
v___x_909_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__110));
v___x_910_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_910_, 0, v___x_859_);
lean_ctor_set(v___x_910_, 1, v___x_906_);
lean_ctor_set(v___x_910_, 2, v___x_908_);
lean_ctor_set(v___x_910_, 3, v___x_909_);
v___x_911_ = lean_unsigned_to_nat(9u);
v___x_912_ = lean_mk_empty_array_with_capacity(v___x_911_);
v___x_913_ = lean_array_push(v___x_912_, v___x_871_);
v___x_914_ = lean_array_push(v___x_913_, v___x_876_);
v___x_915_ = lean_array_push(v___x_914_, v___x_881_);
v___x_916_ = lean_array_push(v___x_915_, v___x_885_);
v___x_917_ = lean_array_push(v___x_916_, v___x_890_);
v___x_918_ = lean_array_push(v___x_917_, v___x_895_);
v___x_919_ = lean_array_push(v___x_918_, v___x_900_);
v___x_920_ = lean_array_push(v___x_919_, v___x_905_);
v___x_921_ = lean_array_push(v___x_920_, v___x_910_);
v___x_922_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_922_, 0, v___x_859_);
lean_ctor_set(v___x_922_, 1, v___x_866_);
lean_ctor_set(v___x_922_, 2, v___x_921_);
v___x_923_ = l_Lean_Syntax_node2(v___x_859_, v___x_860_, v___x_865_, v___x_922_);
v___x_924_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_924_, 0, v___x_923_);
lean_ctor_set(v___x_924_, 1, v_a_850_);
return v___x_924_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1___boxed(lean_object* v_x_925_, lean_object* v_a_926_, lean_object* v_a_927_){
_start:
{
lean_object* v_res_928_; 
v_res_928_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termSt__1(v_x_925_, v_a_926_, v_a_927_);
lean_dec_ref(v_a_926_);
return v_res_928_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__stateN__1(lean_object* v_x_929_, lean_object* v_a_930_, lean_object* v_a_931_){
_start:
{
lean_object* v___x_932_; uint8_t v___x_933_; 
v___x_932_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__4));
lean_inc(v_x_929_);
v___x_933_ = l_Lean_Syntax_isOfKind(v_x_929_, v___x_932_);
if (v___x_933_ == 0)
{
lean_object* v___x_934_; lean_object* v___x_935_; 
lean_dec(v_x_929_);
v___x_934_ = lean_box(0);
v___x_935_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_935_, 0, v___x_934_);
lean_ctor_set(v___x_935_, 1, v_a_931_);
return v___x_935_;
}
else
{
lean_object* v___x_936_; lean_object* v___x_937_; lean_object* v___x_938_; uint8_t v___x_939_; 
v___x_936_ = lean_unsigned_to_nat(0u);
v___x_937_ = l_Lean_Syntax_getArg(v_x_929_, v___x_936_);
v___x_938_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__sN__1___closed__1));
lean_inc(v___x_937_);
v___x_939_ = l_Lean_Syntax_isOfKind(v___x_937_, v___x_938_);
if (v___x_939_ == 0)
{
lean_object* v___x_940_; lean_object* v___x_941_; 
lean_dec(v___x_937_);
lean_dec(v_x_929_);
v___x_940_ = lean_box(0);
v___x_941_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_941_, 0, v___x_940_);
lean_ctor_set(v___x_941_, 1, v_a_931_);
return v___x_941_;
}
else
{
lean_object* v___x_942_; lean_object* v___x_943_; lean_object* v___x_944_; uint8_t v___x_945_; 
v___x_942_ = lean_unsigned_to_nat(1u);
v___x_943_ = l_Lean_Syntax_getArg(v_x_929_, v___x_942_);
lean_dec(v_x_929_);
v___x_944_ = lean_unsigned_to_nat(9u);
lean_inc(v___x_943_);
v___x_945_ = l_Lean_Syntax_matchesNull(v___x_943_, v___x_944_);
if (v___x_945_ == 0)
{
lean_object* v___x_946_; lean_object* v___x_947_; 
lean_dec(v___x_943_);
lean_dec(v___x_937_);
v___x_946_ = lean_box(0);
v___x_947_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_947_, 0, v___x_946_);
lean_ctor_set(v___x_947_, 1, v_a_931_);
return v___x_947_;
}
else
{
lean_object* v___x_948_; lean_object* v___x_949_; uint8_t v___x_950_; 
v___x_948_ = l_Lean_Syntax_getArg(v___x_943_, v___x_936_);
v___x_949_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__8));
v___x_950_ = l_Lean_Syntax_matchesIdent(v___x_948_, v___x_949_);
lean_dec(v___x_948_);
if (v___x_950_ == 0)
{
lean_object* v___x_951_; lean_object* v___x_952_; 
lean_dec(v___x_943_);
lean_dec(v___x_937_);
v___x_951_ = lean_box(0);
v___x_952_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_952_, 0, v___x_951_);
lean_ctor_set(v___x_952_, 1, v_a_931_);
return v___x_952_;
}
else
{
lean_object* v___x_953_; lean_object* v___x_954_; uint8_t v___x_955_; 
v___x_953_ = l_Lean_Syntax_getArg(v___x_943_, v___x_942_);
v___x_954_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__23));
v___x_955_ = l_Lean_Syntax_matchesIdent(v___x_953_, v___x_954_);
lean_dec(v___x_953_);
if (v___x_955_ == 0)
{
lean_object* v___x_956_; lean_object* v___x_957_; 
lean_dec(v___x_943_);
lean_dec(v___x_937_);
v___x_956_ = lean_box(0);
v___x_957_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_957_, 0, v___x_956_);
lean_ctor_set(v___x_957_, 1, v_a_931_);
return v___x_957_;
}
else
{
lean_object* v___x_958_; lean_object* v___x_959_; lean_object* v___x_960_; uint8_t v___x_961_; 
v___x_958_ = lean_unsigned_to_nat(2u);
v___x_959_ = l_Lean_Syntax_getArg(v___x_943_, v___x_958_);
v___x_960_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__38));
v___x_961_ = l_Lean_Syntax_matchesIdent(v___x_959_, v___x_960_);
lean_dec(v___x_959_);
if (v___x_961_ == 0)
{
lean_object* v___x_962_; lean_object* v___x_963_; 
lean_dec(v___x_943_);
lean_dec(v___x_937_);
v___x_962_ = lean_box(0);
v___x_963_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_963_, 0, v___x_962_);
lean_ctor_set(v___x_963_, 1, v_a_931_);
return v___x_963_;
}
else
{
lean_object* v___x_964_; lean_object* v___x_965_; lean_object* v___x_966_; uint8_t v___x_967_; 
v___x_964_ = lean_unsigned_to_nat(3u);
v___x_965_ = l_Lean_Syntax_getArg(v___x_943_, v___x_964_);
v___x_966_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termS___closed__17));
v___x_967_ = l_Lean_Syntax_isOfKind(v___x_965_, v___x_966_);
if (v___x_967_ == 0)
{
lean_object* v___x_968_; lean_object* v___x_969_; 
lean_dec(v___x_943_);
lean_dec(v___x_937_);
v___x_968_ = lean_box(0);
v___x_969_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_969_, 0, v___x_968_);
lean_ctor_set(v___x_969_, 1, v_a_931_);
return v___x_969_;
}
else
{
lean_object* v___x_970_; lean_object* v___x_971_; lean_object* v___x_972_; uint8_t v___x_973_; 
v___x_970_ = lean_unsigned_to_nat(4u);
v___x_971_ = l_Lean_Syntax_getArg(v___x_943_, v___x_970_);
v___x_972_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termS__1___closed__15));
v___x_973_ = l_Lean_Syntax_matchesIdent(v___x_971_, v___x_972_);
lean_dec(v___x_971_);
if (v___x_973_ == 0)
{
lean_object* v___x_974_; lean_object* v___x_975_; 
lean_dec(v___x_943_);
lean_dec(v___x_937_);
v___x_974_ = lean_box(0);
v___x_975_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_975_, 0, v___x_974_);
lean_ctor_set(v___x_975_, 1, v_a_931_);
return v___x_975_;
}
else
{
lean_object* v___x_976_; lean_object* v___x_977_; lean_object* v___x_978_; uint8_t v___x_979_; 
v___x_976_ = lean_unsigned_to_nat(5u);
v___x_977_ = l_Lean_Syntax_getArg(v___x_943_, v___x_976_);
v___x_978_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__53));
v___x_979_ = l_Lean_Syntax_matchesIdent(v___x_977_, v___x_978_);
lean_dec(v___x_977_);
if (v___x_979_ == 0)
{
lean_object* v___x_980_; lean_object* v___x_981_; 
lean_dec(v___x_943_);
lean_dec(v___x_937_);
v___x_980_ = lean_box(0);
v___x_981_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_981_, 0, v___x_980_);
lean_ctor_set(v___x_981_, 1, v_a_931_);
return v___x_981_;
}
else
{
lean_object* v___x_982_; lean_object* v___x_983_; lean_object* v___x_984_; uint8_t v___x_985_; 
v___x_982_ = lean_unsigned_to_nat(6u);
v___x_983_ = l_Lean_Syntax_getArg(v___x_943_, v___x_982_);
v___x_984_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__68));
v___x_985_ = l_Lean_Syntax_matchesIdent(v___x_983_, v___x_984_);
lean_dec(v___x_983_);
if (v___x_985_ == 0)
{
lean_object* v___x_986_; lean_object* v___x_987_; 
lean_dec(v___x_943_);
lean_dec(v___x_937_);
v___x_986_ = lean_box(0);
v___x_987_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_987_, 0, v___x_986_);
lean_ctor_set(v___x_987_, 1, v_a_931_);
return v___x_987_;
}
else
{
lean_object* v___x_988_; lean_object* v___x_989_; lean_object* v___x_990_; uint8_t v___x_991_; 
v___x_988_ = lean_unsigned_to_nat(7u);
v___x_989_ = l_Lean_Syntax_getArg(v___x_943_, v___x_988_);
v___x_990_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__83));
v___x_991_ = l_Lean_Syntax_matchesIdent(v___x_989_, v___x_990_);
lean_dec(v___x_989_);
if (v___x_991_ == 0)
{
lean_object* v___x_992_; lean_object* v___x_993_; 
lean_dec(v___x_943_);
lean_dec(v___x_937_);
v___x_992_ = lean_box(0);
v___x_993_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_993_, 0, v___x_992_);
lean_ctor_set(v___x_993_, 1, v_a_931_);
return v___x_993_;
}
else
{
lean_object* v___x_994_; lean_object* v___x_995_; lean_object* v___x_996_; uint8_t v___x_997_; 
v___x_994_ = lean_unsigned_to_nat(8u);
v___x_995_ = l_Lean_Syntax_getArg(v___x_943_, v___x_994_);
lean_dec(v___x_943_);
v___x_996_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______macroRules____private__TensorEngine__Proofs__NormLimit__Final__0__TensorEngine__Programs__NormNet__termRw__1___closed__98));
v___x_997_ = l_Lean_Syntax_matchesIdent(v___x_995_, v___x_996_);
lean_dec(v___x_995_);
if (v___x_997_ == 0)
{
lean_object* v___x_998_; lean_object* v___x_999_; 
lean_dec(v___x_937_);
v___x_998_ = lean_box(0);
v___x_999_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_999_, 0, v___x_998_);
lean_ctor_set(v___x_999_, 1, v_a_931_);
return v___x_999_;
}
else
{
lean_object* v_ref_1000_; uint8_t v___x_1001_; lean_object* v___x_1002_; lean_object* v___x_1003_; lean_object* v___x_1004_; lean_object* v___x_1005_; lean_object* v___x_1006_; lean_object* v___x_1007_; 
v_ref_1000_ = l_Lean_replaceRef(v___x_937_, v_a_930_);
lean_dec(v___x_937_);
v___x_1001_ = 0;
v___x_1002_ = l_Lean_SourceInfo_fromRef(v_ref_1000_, v___x_1001_);
lean_dec(v_ref_1000_);
v___x_1003_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__1));
v___x_1004_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet_termSt___closed__2));
lean_inc(v___x_1002_);
v___x_1005_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1005_, 0, v___x_1002_);
lean_ctor_set(v___x_1005_, 1, v___x_1004_);
v___x_1006_ = l_Lean_Syntax_node1(v___x_1002_, v___x_1003_, v___x_1005_);
v___x_1007_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1007_, 0, v___x_1006_);
lean_ctor_set(v___x_1007_, 1, v_a_931_);
return v___x_1007_;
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
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__stateN__1___boxed(lean_object* v_x_1008_, lean_object* v_a_1009_, lean_object* v_a_1010_){
_start:
{
lean_object* v_res_1011_; 
v_res_1011_ = lp_TensorEngine___private_TensorEngine_Proofs_NormLimit_Final_0__TensorEngine_Programs_NormNet___aux__TensorEngine__Proofs__NormLimit__Final______unexpand__TensorEngine__Programs__NormNet__stateN__1(v_x_1008_, v_a_1009_, v_a_1010_);
lean_dec(v_a_1009_);
return v_res_1011_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Norm(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormLimit_Scale(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormLimit_Final(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Norm(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormLimit_Scale(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
