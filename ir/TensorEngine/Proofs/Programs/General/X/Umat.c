// Lean compiler output
// Module: TensorEngine.Proofs.Programs.General.X.Umat
// Imports: public import Init public meta import Init public import Mathlib.Probability.Moments.Basic public import TensorEngine.Proofs.Programs.General.Split public import TensorEngine.Proofs.Programs.General.X.Answers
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
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr3(lean_object*, lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesNull(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesIdent(lean_object*, lean_object*);
lean_object* l_Lean_replaceRef(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(192, 30, 155, 253, 35, 201, 100, 47)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "General"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__8_value),LEAN_SCALAR_PTR_LITERAL(210, 61, 94, 41, 78, 31, 122, 79)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__9_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "X"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__9_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value),LEAN_SCALAR_PTR_LITERAL(36, 57, 75, 14, 166, 106, 34, 85)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Umat"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__12_value),LEAN_SCALAR_PTR_LITERAL(214, 74, 209, 211, 192, 137, 137, 34)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__13_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(255, 0, 170, 215, 109, 180, 202, 92)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__14_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(100, 255, 254, 42, 86, 92, 34, 239)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(195, 153, 28, 82, 157, 102, 117, 250)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "GenX"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__17_value),LEAN_SCALAR_PTR_LITERAL(160, 161, 178, 233, 194, 227, 185, 81)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__18_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "termQ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__19_value),LEAN_SCALAR_PTR_LITERAL(20, 28, 98, 243, 78, 14, 8, 193)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__20_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "q"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__21_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__20_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__22_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__23_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__23_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "qd"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__5_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__6;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(72, 235, 179, 198, 208, 48, 126, 61)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__17_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(203, 66, 143, 177, 170, 145, 58, 124)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__15_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__18_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__19_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__20_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__22_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__22_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__22_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__22_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__17_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__22_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__23_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Finset"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__24_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(87, 75, 221, 45, 221, 79, 84, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__25_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__25_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__26_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "ProbabilityTheory"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(54, 221, 47, 243, 142, 200, 232, 123)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__28_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__29_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "MeasureTheory"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__30_value),LEAN_SCALAR_PTR_LITERAL(15, 237, 169, 28, 227, 202, 14, 52)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__31_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__31_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__32_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__32_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__33_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__29_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__33_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__26_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__34_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__23_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__35_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__36_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "cls"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__37_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__37_value),LEAN_SCALAR_PTR_LITERAL(28, 113, 141, 155, 240, 79, 69, 244)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__39_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__40_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__40_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__40_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__40_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__37_value),LEAN_SCALAR_PTR_LITERAL(8, 192, 211, 51, 110, 148, 80, 173)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__40 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__40_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__40_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__41 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__41_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__42_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "mat"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__43_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__43_value),LEAN_SCALAR_PTR_LITERAL(115, 157, 175, 103, 27, 167, 21, 116)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__45 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__45_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__43_value),LEAN_SCALAR_PTR_LITERAL(115, 157, 175, 103, 27, 167, 21, 116)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__46_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "_@"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__47 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__47_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__46_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__47_value),LEAN_SCALAR_PTR_LITERAL(6, 194, 40, 172, 99, 222, 73, 88)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__48_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(49, 9, 158, 216, 41, 45, 115, 184)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__49 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__49_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__4_value),LEAN_SCALAR_PTR_LITERAL(18, 149, 167, 253, 254, 17, 177, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__50_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__50_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(21, 253, 255, 52, 114, 247, 219, 43)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__51_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__51_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__8_value),LEAN_SCALAR_PTR_LITERAL(203, 33, 205, 95, 188, 64, 34, 66)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__52 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__52_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__52_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value),LEAN_SCALAR_PTR_LITERAL(17, 130, 76, 118, 221, 224, 217, 40)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__53_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__12_value),LEAN_SCALAR_PTR_LITERAL(39, 47, 168, 139, 131, 176, 172, 100)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__54_value),((lean_object*)(((size_t)(2121837812) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(160, 121, 189, 96, 111, 200, 202, 193)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__55 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__55_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "_hygCtx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__56 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__56_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__55_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__56_value),LEAN_SCALAR_PTR_LITERAL(183, 5, 69, 25, 99, 215, 129, 15)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__57 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__57_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "_hyg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__58 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__58_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__57_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__58_value),LEAN_SCALAR_PTR_LITERAL(31, 243, 70, 202, 194, 89, 65, 250)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__59 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__59_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__59_value),((lean_object*)(((size_t)(22) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(168, 232, 21, 76, 56, 144, 210, 232)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__60 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__60_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__60_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__61 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__61_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__62 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__62_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "tr"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__63_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__63_value),LEAN_SCALAR_PTR_LITERAL(252, 243, 189, 135, 44, 152, 84, 96)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__65 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__65_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__63_value),LEAN_SCALAR_PTR_LITERAL(252, 243, 189, 135, 44, 152, 84, 96)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__66 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__66_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__66_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__47_value),LEAN_SCALAR_PTR_LITERAL(245, 141, 225, 255, 181, 150, 42, 37)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__67 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__67_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__67_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(54, 48, 178, 114, 216, 115, 68, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__68 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__68_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__68_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__4_value),LEAN_SCALAR_PTR_LITERAL(209, 222, 80, 121, 36, 151, 17, 23)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__69 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__69_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__69_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(106, 126, 173, 100, 180, 202, 122, 104)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__70 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__70_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__70_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__8_value),LEAN_SCALAR_PTR_LITERAL(32, 187, 169, 223, 210, 158, 109, 152)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__71 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__71_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__71_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value),LEAN_SCALAR_PTR_LITERAL(94, 234, 116, 254, 243, 48, 155, 206)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__72 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__72_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__72_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__12_value),LEAN_SCALAR_PTR_LITERAL(212, 158, 19, 24, 6, 241, 132, 45)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__73 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__73_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__73_value),((lean_object*)(((size_t)(2121837812) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(207, 103, 228, 179, 230, 39, 23, 222)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__74 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__74_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__74_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__56_value),LEAN_SCALAR_PTR_LITERAL(132, 20, 252, 105, 74, 184, 153, 234)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__75 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__75_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__75_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__58_value),LEAN_SCALAR_PTR_LITERAL(16, 130, 162, 12, 246, 155, 239, 75)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__76 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__76_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__76_value),((lean_object*)(((size_t)(23) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(48, 79, 223, 15, 201, 121, 197, 169)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__77 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__77_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__77_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__78 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__78_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__79 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__79_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__80 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__80_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value),LEAN_SCALAR_PTR_LITERAL(65, 0, 14, 115, 192, 130, 41, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__82 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__82_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value),LEAN_SCALAR_PTR_LITERAL(65, 0, 14, 115, 192, 130, 41, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__83 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__83_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__83_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__47_value),LEAN_SCALAR_PTR_LITERAL(140, 110, 221, 82, 66, 46, 48, 166)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__84 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__84_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__85_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__84_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(51, 118, 233, 227, 105, 69, 214, 167)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__85 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__85_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__85_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__4_value),LEAN_SCALAR_PTR_LITERAL(232, 140, 24, 25, 38, 88, 81, 33)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__86 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__86_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__86_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(151, 230, 45, 132, 197, 43, 56, 251)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__87 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__87_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__87_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__8_value),LEAN_SCALAR_PTR_LITERAL(33, 17, 234, 15, 100, 65, 243, 219)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__88 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__88_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__89_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__88_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value),LEAN_SCALAR_PTR_LITERAL(243, 133, 169, 80, 69, 247, 121, 241)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__89 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__89_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__89_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__12_value),LEAN_SCALAR_PTR_LITERAL(221, 117, 203, 251, 250, 155, 91, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__90 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__90_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__90_value),((lean_object*)(((size_t)(2121837812) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(226, 109, 54, 78, 182, 192, 148, 121)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__91 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__91_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__91_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__56_value),LEAN_SCALAR_PTR_LITERAL(205, 243, 152, 106, 252, 90, 91, 197)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__92 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__92_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__92_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__58_value),LEAN_SCALAR_PTR_LITERAL(13, 244, 165, 49, 159, 97, 151, 207)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__93 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__93_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__94_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__93_value),((lean_object*)(((size_t)(24) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(43, 132, 254, 54, 4, 193, 25, 32)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__94 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__94_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__95_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__94_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__95 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__95_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__96_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__95_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__96 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__96_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__97_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "G"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__97 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__97_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__99_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__97_value),LEAN_SCALAR_PTR_LITERAL(101, 55, 191, 37, 243, 21, 34, 158)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__99 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__99_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__100_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__97_value),LEAN_SCALAR_PTR_LITERAL(101, 55, 191, 37, 243, 21, 34, 158)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__100 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__100_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__101_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__100_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__47_value),LEAN_SCALAR_PTR_LITERAL(216, 211, 51, 65, 145, 150, 96, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__101 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__101_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__102_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__101_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(111, 247, 229, 218, 183, 5, 240, 223)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__102 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__102_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__103_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__102_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__4_value),LEAN_SCALAR_PTR_LITERAL(164, 5, 109, 8, 72, 167, 127, 172)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__103 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__103_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__104_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__103_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(3, 72, 143, 160, 245, 243, 63, 201)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__104 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__104_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__105_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__104_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__8_value),LEAN_SCALAR_PTR_LITERAL(253, 149, 36, 17, 173, 223, 245, 52)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__105 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__105_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__106_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__105_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value),LEAN_SCALAR_PTR_LITERAL(215, 86, 135, 168, 27, 162, 127, 180)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__106 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__106_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__107_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__106_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__12_value),LEAN_SCALAR_PTR_LITERAL(145, 238, 138, 103, 220, 246, 54, 204)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__107 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__107_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__108_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__108;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__109_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__109;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__110_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__110;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__111_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__111;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__112_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__112;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__114_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "k"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__114 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__114_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__115_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__115;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__116_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__114_value),LEAN_SCALAR_PTR_LITERAL(97, 52, 149, 243, 146, 99, 67, 163)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__116 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__116_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__117_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__114_value),LEAN_SCALAR_PTR_LITERAL(97, 52, 149, 243, 146, 99, 67, 163)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__117 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__117_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__118_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__117_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__47_value),LEAN_SCALAR_PTR_LITERAL(44, 229, 31, 30, 130, 105, 98, 246)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__118 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__118_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__119_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__118_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(19, 188, 181, 251, 229, 41, 16, 59)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__119 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__119_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__120_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__119_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__4_value),LEAN_SCALAR_PTR_LITERAL(136, 173, 236, 56, 224, 254, 112, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__120 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__120_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__121_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__120_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(183, 67, 105, 120, 127, 238, 20, 98)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__121 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__121_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__122_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__121_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__8_value),LEAN_SCALAR_PTR_LITERAL(193, 164, 62, 165, 239, 13, 245, 86)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__122 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__122_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__123_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__122_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10_value),LEAN_SCALAR_PTR_LITERAL(147, 159, 193, 242, 236, 122, 65, 150)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__123 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__123_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__124_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__123_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__12_value),LEAN_SCALAR_PTR_LITERAL(125, 218, 125, 154, 209, 126, 22, 166)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__124 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__124_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__125_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__125;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__126_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__126;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__127_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__127;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__128_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__128;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__129_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__129;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__130_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__130;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "termPX_"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__0_value),LEAN_SCALAR_PTR_LITERAL(67, 93, 182, 203, 212, 194, 83, 242)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "andthen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__2_value),LEAN_SCALAR_PTR_LITERAL(40, 255, 78, 30, 143, 119, 117, 174)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "PX"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__4_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__6_value),LEAN_SCALAR_PTR_LITERAL(187, 230, 181, 162, 253, 146, 122, 119)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 7}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__7_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__1_value),((lean_object*)(((size_t)(1022) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__9_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__10_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX__ = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "piPerp"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(201, 193, 239, 128, 69, 48, 206, 155)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__17_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(250, 210, 224, 40, 183, 152, 207, 163)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "fClass"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__6_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__7;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(66, 145, 145, 47, 224, 107, 247, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__9_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__9_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__9_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__9_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(214, 204, 218, 177, 123, 59, 31, 219)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__10_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__11_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "termPY_"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__0_value),LEAN_SCALAR_PTR_LITERAL(101, 170, 212, 100, 10, 207, 23, 7)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "PY"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__1_value),((lean_object*)(((size_t)(1022) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__4_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__5_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY__ = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "bClass"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(127, 188, 117, 46, 247, 226, 86, 159)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(147, 205, 252, 13, 102, 140, 36, 142)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__2___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__6(void){
_start:
{
lean_object* v___x_64_; lean_object* v___x_65_; 
v___x_64_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__5));
v___x_65_ = l_String_toRawSubstring_x27(v___x_64_);
return v___x_65_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21(void){
_start:
{
lean_object* v___x_99_; lean_object* v___x_100_; 
v___x_99_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__20));
v___x_100_ = l_String_toRawSubstring_x27(v___x_99_);
return v___x_100_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38(void){
_start:
{
lean_object* v___x_135_; lean_object* v___x_136_; 
v___x_135_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__37));
v___x_136_ = l_String_toRawSubstring_x27(v___x_135_);
return v___x_136_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44(void){
_start:
{
lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_150_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__43));
v___x_151_ = l_String_toRawSubstring_x27(v___x_150_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64(void){
_start:
{
lean_object* v___x_200_; lean_object* v___x_201_; 
v___x_200_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__63));
v___x_201_ = l_String_toRawSubstring_x27(v___x_200_);
return v___x_201_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81(void){
_start:
{
lean_object* v___x_247_; lean_object* v___x_248_; 
v___x_247_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__10));
v___x_248_ = l_String_toRawSubstring_x27(v___x_247_);
return v___x_248_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98(void){
_start:
{
lean_object* v___x_294_; lean_object* v___x_295_; 
v___x_294_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__97));
v___x_295_ = l_String_toRawSubstring_x27(v___x_294_);
return v___x_295_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__108(void){
_start:
{
lean_object* v___x_322_; lean_object* v___x_323_; lean_object* v___x_324_; 
v___x_322_ = lean_unsigned_to_nat(3256449545u);
v___x_323_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__107));
v___x_324_ = l_Lean_Name_num___override(v___x_323_, v___x_322_);
return v___x_324_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__109(void){
_start:
{
lean_object* v___x_325_; lean_object* v___x_326_; lean_object* v___x_327_; 
v___x_325_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__56));
v___x_326_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__108, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__108_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__108);
v___x_327_ = l_Lean_Name_str___override(v___x_326_, v___x_325_);
return v___x_327_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__110(void){
_start:
{
lean_object* v___x_328_; lean_object* v___x_329_; lean_object* v___x_330_; 
v___x_328_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__58));
v___x_329_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__109, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__109_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__109);
v___x_330_ = l_Lean_Name_str___override(v___x_329_, v___x_328_);
return v___x_330_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__111(void){
_start:
{
lean_object* v___x_331_; lean_object* v___x_332_; lean_object* v___x_333_; 
v___x_331_ = lean_unsigned_to_nat(41u);
v___x_332_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__110, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__110_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__110);
v___x_333_ = l_Lean_Name_num___override(v___x_332_, v___x_331_);
return v___x_333_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__112(void){
_start:
{
lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; 
v___x_334_ = lean_box(0);
v___x_335_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__111, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__111_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__111);
v___x_336_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_336_, 0, v___x_335_);
lean_ctor_set(v___x_336_, 1, v___x_334_);
return v___x_336_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113(void){
_start:
{
lean_object* v___x_337_; lean_object* v___x_338_; lean_object* v___x_339_; 
v___x_337_ = lean_box(0);
v___x_338_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__112, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__112_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__112);
v___x_339_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_339_, 0, v___x_338_);
lean_ctor_set(v___x_339_, 1, v___x_337_);
return v___x_339_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__115(void){
_start:
{
lean_object* v___x_341_; lean_object* v___x_342_; 
v___x_341_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__114));
v___x_342_ = l_String_toRawSubstring_x27(v___x_341_);
return v___x_342_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__125(void){
_start:
{
lean_object* v___x_369_; lean_object* v___x_370_; lean_object* v___x_371_; 
v___x_369_ = lean_unsigned_to_nat(3256449545u);
v___x_370_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__124));
v___x_371_ = l_Lean_Name_num___override(v___x_370_, v___x_369_);
return v___x_371_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__126(void){
_start:
{
lean_object* v___x_372_; lean_object* v___x_373_; lean_object* v___x_374_; 
v___x_372_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__56));
v___x_373_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__125, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__125_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__125);
v___x_374_ = l_Lean_Name_str___override(v___x_373_, v___x_372_);
return v___x_374_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__127(void){
_start:
{
lean_object* v___x_375_; lean_object* v___x_376_; lean_object* v___x_377_; 
v___x_375_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__58));
v___x_376_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__126, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__126_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__126);
v___x_377_ = l_Lean_Name_str___override(v___x_376_, v___x_375_);
return v___x_377_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__128(void){
_start:
{
lean_object* v___x_378_; lean_object* v___x_379_; lean_object* v___x_380_; 
v___x_378_ = lean_unsigned_to_nat(40u);
v___x_379_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__127, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__127_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__127);
v___x_380_ = l_Lean_Name_num___override(v___x_379_, v___x_378_);
return v___x_380_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__129(void){
_start:
{
lean_object* v___x_381_; lean_object* v___x_382_; lean_object* v___x_383_; 
v___x_381_ = lean_box(0);
v___x_382_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__128, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__128_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__128);
v___x_383_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_383_, 0, v___x_382_);
lean_ctor_set(v___x_383_, 1, v___x_381_);
return v___x_383_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__130(void){
_start:
{
lean_object* v___x_384_; lean_object* v___x_385_; lean_object* v___x_386_; 
v___x_384_ = lean_box(0);
v___x_385_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__129, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__129_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__129);
v___x_386_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_386_, 0, v___x_385_);
lean_ctor_set(v___x_386_, 1, v___x_384_);
return v___x_386_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1(lean_object* v_x_387_, lean_object* v_a_388_, lean_object* v_a_389_){
_start:
{
lean_object* v___x_390_; lean_object* v___x_391_; uint8_t v___x_392_; 
v___x_390_ = lean_box(0);
v___x_391_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__20));
v___x_392_ = l_Lean_Syntax_isOfKind(v_x_387_, v___x_391_);
if (v___x_392_ == 0)
{
lean_object* v___x_393_; lean_object* v___x_394_; 
v___x_393_ = lean_box(1);
v___x_394_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_394_, 0, v___x_393_);
lean_ctor_set(v___x_394_, 1, v_a_389_);
return v___x_394_;
}
else
{
lean_object* v_quotContext_395_; lean_object* v_currMacroScope_396_; lean_object* v_ref_397_; uint8_t v___x_398_; lean_object* v___x_399_; lean_object* v___x_400_; lean_object* v___x_401_; lean_object* v___x_402_; lean_object* v___x_403_; lean_object* v___x_404_; lean_object* v___x_405_; lean_object* v___x_406_; lean_object* v___x_407_; lean_object* v___x_408_; lean_object* v___x_409_; lean_object* v___x_410_; lean_object* v___x_411_; lean_object* v___x_412_; lean_object* v___x_413_; lean_object* v___x_414_; lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_417_; lean_object* v___x_418_; lean_object* v___x_419_; lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; lean_object* v___x_423_; lean_object* v___x_424_; lean_object* v___x_425_; lean_object* v___x_426_; lean_object* v___x_427_; lean_object* v___x_428_; lean_object* v___x_429_; lean_object* v___x_430_; lean_object* v___x_431_; lean_object* v___x_432_; lean_object* v___x_433_; lean_object* v___x_434_; lean_object* v___x_435_; lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; lean_object* v___x_439_; lean_object* v___x_440_; lean_object* v___x_441_; lean_object* v___x_442_; lean_object* v___x_443_; lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___x_446_; lean_object* v___x_447_; lean_object* v___x_448_; lean_object* v___x_449_; lean_object* v___x_450_; lean_object* v___x_451_; lean_object* v___x_452_; lean_object* v___x_453_; lean_object* v___x_454_; lean_object* v___x_455_; 
v_quotContext_395_ = lean_ctor_get(v_a_388_, 1);
v_currMacroScope_396_ = lean_ctor_get(v_a_388_, 2);
v_ref_397_ = lean_ctor_get(v_a_388_, 5);
v___x_398_ = 0;
v___x_399_ = l_Lean_SourceInfo_fromRef(v_ref_397_, v___x_398_);
v___x_400_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4));
v___x_401_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__6);
v___x_402_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__7));
lean_inc_n(v_currMacroScope_396_, 8);
lean_inc_n(v_quotContext_395_, 8);
v___x_403_ = l_Lean_addMacroScope(v_quotContext_395_, v___x_402_, v_currMacroScope_396_);
v___x_404_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__10));
lean_inc_n(v___x_399_, 16);
v___x_405_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_405_, 0, v___x_399_);
lean_ctor_set(v___x_405_, 1, v___x_401_);
lean_ctor_set(v___x_405_, 2, v___x_403_);
lean_ctor_set(v___x_405_, 3, v___x_404_);
v___x_406_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__12));
v___x_407_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14));
v___x_408_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16));
v___x_409_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__17));
v___x_410_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_410_, 0, v___x_399_);
lean_ctor_set(v___x_410_, 1, v___x_409_);
v___x_411_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__19));
v___x_412_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21);
v___x_413_ = l_Lean_addMacroScope(v_quotContext_395_, v___x_390_, v_currMacroScope_396_);
v___x_414_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__36));
v___x_415_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_415_, 0, v___x_399_);
lean_ctor_set(v___x_415_, 1, v___x_412_);
lean_ctor_set(v___x_415_, 2, v___x_413_);
lean_ctor_set(v___x_415_, 3, v___x_414_);
v___x_416_ = l_Lean_Syntax_node1(v___x_399_, v___x_411_, v___x_415_);
v___x_417_ = l_Lean_Syntax_node2(v___x_399_, v___x_408_, v___x_410_, v___x_416_);
v___x_418_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38);
v___x_419_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__39));
v___x_420_ = l_Lean_addMacroScope(v_quotContext_395_, v___x_419_, v_currMacroScope_396_);
v___x_421_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__42));
v___x_422_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_422_, 0, v___x_399_);
lean_ctor_set(v___x_422_, 1, v___x_418_);
lean_ctor_set(v___x_422_, 2, v___x_420_);
lean_ctor_set(v___x_422_, 3, v___x_421_);
v___x_423_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44);
v___x_424_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__45));
v___x_425_ = l_Lean_addMacroScope(v_quotContext_395_, v___x_424_, v_currMacroScope_396_);
v___x_426_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__62));
v___x_427_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_427_, 0, v___x_399_);
lean_ctor_set(v___x_427_, 1, v___x_423_);
lean_ctor_set(v___x_427_, 2, v___x_425_);
lean_ctor_set(v___x_427_, 3, v___x_426_);
v___x_428_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64);
v___x_429_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__65));
v___x_430_ = l_Lean_addMacroScope(v_quotContext_395_, v___x_429_, v_currMacroScope_396_);
v___x_431_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__79));
v___x_432_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_432_, 0, v___x_399_);
lean_ctor_set(v___x_432_, 1, v___x_428_);
lean_ctor_set(v___x_432_, 2, v___x_430_);
lean_ctor_set(v___x_432_, 3, v___x_431_);
v___x_433_ = l_Lean_Syntax_node2(v___x_399_, v___x_406_, v___x_427_, v___x_432_);
v___x_434_ = l_Lean_Syntax_node2(v___x_399_, v___x_400_, v___x_422_, v___x_433_);
v___x_435_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__80));
v___x_436_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_436_, 0, v___x_399_);
lean_ctor_set(v___x_436_, 1, v___x_435_);
v___x_437_ = l_Lean_Syntax_node3(v___x_399_, v___x_407_, v___x_417_, v___x_434_, v___x_436_);
v___x_438_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81);
v___x_439_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__82));
v___x_440_ = l_Lean_addMacroScope(v_quotContext_395_, v___x_439_, v_currMacroScope_396_);
v___x_441_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__96));
v___x_442_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_442_, 0, v___x_399_);
lean_ctor_set(v___x_442_, 1, v___x_438_);
lean_ctor_set(v___x_442_, 2, v___x_440_);
lean_ctor_set(v___x_442_, 3, v___x_441_);
v___x_443_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98);
v___x_444_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__99));
v___x_445_ = l_Lean_addMacroScope(v_quotContext_395_, v___x_444_, v_currMacroScope_396_);
v___x_446_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113);
v___x_447_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_447_, 0, v___x_399_);
lean_ctor_set(v___x_447_, 1, v___x_443_);
lean_ctor_set(v___x_447_, 2, v___x_445_);
lean_ctor_set(v___x_447_, 3, v___x_446_);
v___x_448_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__115, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__115_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__115);
v___x_449_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__116));
v___x_450_ = l_Lean_addMacroScope(v_quotContext_395_, v___x_449_, v_currMacroScope_396_);
v___x_451_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__130, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__130_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__130);
v___x_452_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_452_, 0, v___x_399_);
lean_ctor_set(v___x_452_, 1, v___x_448_);
lean_ctor_set(v___x_452_, 2, v___x_450_);
lean_ctor_set(v___x_452_, 3, v___x_451_);
v___x_453_ = l_Lean_Syntax_node4(v___x_399_, v___x_406_, v___x_437_, v___x_442_, v___x_447_, v___x_452_);
v___x_454_ = l_Lean_Syntax_node2(v___x_399_, v___x_400_, v___x_405_, v___x_453_);
v___x_455_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_455_, 0, v___x_454_);
lean_ctor_set(v___x_455_, 1, v_a_389_);
return v___x_455_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___boxed(lean_object* v_x_456_, lean_object* v_a_457_, lean_object* v_a_458_){
_start:
{
lean_object* v_res_459_; 
v_res_459_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1(v_x_456_, v_a_457_, v_a_458_);
lean_dec_ref(v_a_457_);
return v_res_459_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1(lean_object* v_x_463_, lean_object* v_a_464_, lean_object* v_a_465_){
_start:
{
lean_object* v___x_466_; uint8_t v___x_467_; 
v___x_466_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4));
lean_inc(v_x_463_);
v___x_467_ = l_Lean_Syntax_isOfKind(v_x_463_, v___x_466_);
if (v___x_467_ == 0)
{
lean_object* v___x_468_; lean_object* v___x_469_; 
lean_dec(v_x_463_);
v___x_468_ = lean_box(0);
v___x_469_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_469_, 0, v___x_468_);
lean_ctor_set(v___x_469_, 1, v_a_465_);
return v___x_469_;
}
else
{
lean_object* v___x_470_; lean_object* v___x_471_; lean_object* v___x_472_; uint8_t v___x_473_; 
v___x_470_ = lean_unsigned_to_nat(0u);
v___x_471_ = l_Lean_Syntax_getArg(v_x_463_, v___x_470_);
v___x_472_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__1));
lean_inc(v___x_471_);
v___x_473_ = l_Lean_Syntax_isOfKind(v___x_471_, v___x_472_);
if (v___x_473_ == 0)
{
lean_object* v___x_474_; lean_object* v___x_475_; 
lean_dec(v___x_471_);
lean_dec(v_x_463_);
v___x_474_ = lean_box(0);
v___x_475_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_475_, 0, v___x_474_);
lean_ctor_set(v___x_475_, 1, v_a_465_);
return v___x_475_;
}
else
{
lean_object* v___x_476_; lean_object* v___x_477_; lean_object* v___x_478_; uint8_t v___x_479_; 
v___x_476_ = lean_unsigned_to_nat(1u);
v___x_477_ = l_Lean_Syntax_getArg(v_x_463_, v___x_476_);
lean_dec(v_x_463_);
v___x_478_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_477_);
v___x_479_ = l_Lean_Syntax_matchesNull(v___x_477_, v___x_478_);
if (v___x_479_ == 0)
{
lean_object* v___x_480_; lean_object* v___x_481_; 
lean_dec(v___x_477_);
lean_dec(v___x_471_);
v___x_480_ = lean_box(0);
v___x_481_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_481_, 0, v___x_480_);
lean_ctor_set(v___x_481_, 1, v_a_465_);
return v___x_481_;
}
else
{
lean_object* v___x_482_; uint8_t v___x_483_; 
v___x_482_ = l_Lean_Syntax_getArg(v___x_477_, v___x_470_);
lean_inc(v___x_482_);
v___x_483_ = l_Lean_Syntax_isOfKind(v___x_482_, v___x_466_);
if (v___x_483_ == 0)
{
lean_object* v___x_484_; lean_object* v___x_485_; 
lean_dec(v___x_482_);
lean_dec(v___x_477_);
lean_dec(v___x_471_);
v___x_484_ = lean_box(0);
v___x_485_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_485_, 0, v___x_484_);
lean_ctor_set(v___x_485_, 1, v_a_465_);
return v___x_485_;
}
else
{
lean_object* v___x_486_; lean_object* v___x_487_; uint8_t v___x_488_; 
v___x_486_ = l_Lean_Syntax_getArg(v___x_482_, v___x_470_);
v___x_487_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__39));
v___x_488_ = l_Lean_Syntax_matchesIdent(v___x_486_, v___x_487_);
lean_dec(v___x_486_);
if (v___x_488_ == 0)
{
lean_object* v___x_489_; lean_object* v___x_490_; 
lean_dec(v___x_482_);
lean_dec(v___x_477_);
lean_dec(v___x_471_);
v___x_489_ = lean_box(0);
v___x_490_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_490_, 0, v___x_489_);
lean_ctor_set(v___x_490_, 1, v_a_465_);
return v___x_490_;
}
else
{
lean_object* v___x_491_; lean_object* v___x_492_; uint8_t v___x_493_; 
v___x_491_ = l_Lean_Syntax_getArg(v___x_482_, v___x_476_);
lean_dec(v___x_482_);
v___x_492_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_491_);
v___x_493_ = l_Lean_Syntax_matchesNull(v___x_491_, v___x_492_);
if (v___x_493_ == 0)
{
lean_object* v___x_494_; lean_object* v___x_495_; 
lean_dec(v___x_491_);
lean_dec(v___x_477_);
lean_dec(v___x_471_);
v___x_494_ = lean_box(0);
v___x_495_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_495_, 0, v___x_494_);
lean_ctor_set(v___x_495_, 1, v_a_465_);
return v___x_495_;
}
else
{
lean_object* v___x_496_; lean_object* v___x_497_; uint8_t v___x_498_; 
v___x_496_ = l_Lean_Syntax_getArg(v___x_491_, v___x_470_);
v___x_497_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__45));
v___x_498_ = l_Lean_Syntax_matchesIdent(v___x_496_, v___x_497_);
lean_dec(v___x_496_);
if (v___x_498_ == 0)
{
lean_object* v___x_499_; lean_object* v___x_500_; 
lean_dec(v___x_491_);
lean_dec(v___x_477_);
lean_dec(v___x_471_);
v___x_499_ = lean_box(0);
v___x_500_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_500_, 0, v___x_499_);
lean_ctor_set(v___x_500_, 1, v_a_465_);
return v___x_500_;
}
else
{
lean_object* v___x_501_; lean_object* v___x_502_; uint8_t v___x_503_; 
v___x_501_ = l_Lean_Syntax_getArg(v___x_491_, v___x_476_);
lean_dec(v___x_491_);
v___x_502_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__65));
v___x_503_ = l_Lean_Syntax_matchesIdent(v___x_501_, v___x_502_);
lean_dec(v___x_501_);
if (v___x_503_ == 0)
{
lean_object* v___x_504_; lean_object* v___x_505_; 
lean_dec(v___x_477_);
lean_dec(v___x_471_);
v___x_504_ = lean_box(0);
v___x_505_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_505_, 0, v___x_504_);
lean_ctor_set(v___x_505_, 1, v_a_465_);
return v___x_505_;
}
else
{
lean_object* v___x_506_; lean_object* v___x_507_; uint8_t v___x_508_; 
v___x_506_ = l_Lean_Syntax_getArg(v___x_477_, v___x_476_);
v___x_507_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__82));
v___x_508_ = l_Lean_Syntax_matchesIdent(v___x_506_, v___x_507_);
lean_dec(v___x_506_);
if (v___x_508_ == 0)
{
lean_object* v___x_509_; lean_object* v___x_510_; 
lean_dec(v___x_477_);
lean_dec(v___x_471_);
v___x_509_ = lean_box(0);
v___x_510_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_510_, 0, v___x_509_);
lean_ctor_set(v___x_510_, 1, v_a_465_);
return v___x_510_;
}
else
{
lean_object* v___x_511_; lean_object* v___x_512_; uint8_t v___x_513_; 
v___x_511_ = l_Lean_Syntax_getArg(v___x_477_, v___x_492_);
v___x_512_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__99));
v___x_513_ = l_Lean_Syntax_matchesIdent(v___x_511_, v___x_512_);
lean_dec(v___x_511_);
if (v___x_513_ == 0)
{
lean_object* v___x_514_; lean_object* v___x_515_; 
lean_dec(v___x_477_);
lean_dec(v___x_471_);
v___x_514_ = lean_box(0);
v___x_515_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_515_, 0, v___x_514_);
lean_ctor_set(v___x_515_, 1, v_a_465_);
return v___x_515_;
}
else
{
lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; uint8_t v___x_519_; 
v___x_516_ = lean_unsigned_to_nat(3u);
v___x_517_ = l_Lean_Syntax_getArg(v___x_477_, v___x_516_);
lean_dec(v___x_477_);
v___x_518_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__116));
v___x_519_ = l_Lean_Syntax_matchesIdent(v___x_517_, v___x_518_);
lean_dec(v___x_517_);
if (v___x_519_ == 0)
{
lean_object* v___x_520_; lean_object* v___x_521_; 
lean_dec(v___x_471_);
v___x_520_ = lean_box(0);
v___x_521_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_521_, 0, v___x_520_);
lean_ctor_set(v___x_521_, 1, v_a_465_);
return v___x_521_;
}
else
{
lean_object* v_ref_522_; uint8_t v___x_523_; lean_object* v___x_524_; lean_object* v___x_525_; lean_object* v___x_526_; lean_object* v___x_527_; lean_object* v___x_528_; lean_object* v___x_529_; 
v_ref_522_ = l_Lean_replaceRef(v___x_471_, v_a_464_);
lean_dec(v___x_471_);
v___x_523_ = 0;
v___x_524_ = l_Lean_SourceInfo_fromRef(v_ref_522_, v___x_523_);
lean_dec(v_ref_522_);
v___x_525_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__20));
v___x_526_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termQ___closed__21));
lean_inc(v___x_524_);
v___x_527_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_527_, 0, v___x_524_);
lean_ctor_set(v___x_527_, 1, v___x_526_);
v___x_528_ = l_Lean_Syntax_node1(v___x_524_, v___x_525_, v___x_527_);
v___x_529_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_529_, 0, v___x_528_);
lean_ctor_set(v___x_529_, 1, v_a_465_);
return v___x_529_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___boxed(lean_object* v_x_530_, lean_object* v_a_531_, lean_object* v_a_532_){
_start:
{
lean_object* v_res_533_; 
v_res_533_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1(v_x_530_, v_a_531_, v_a_532_);
lean_dec(v_a_531_);
return v_res_533_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__1(void){
_start:
{
lean_object* v___x_560_; lean_object* v___x_561_; 
v___x_560_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__0));
v___x_561_ = l_String_toRawSubstring_x27(v___x_560_);
return v___x_561_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__7(void){
_start:
{
lean_object* v___x_576_; lean_object* v___x_577_; 
v___x_576_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__6));
v___x_577_ = l_String_toRawSubstring_x27(v___x_576_);
return v___x_577_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1(lean_object* v_x_590_, lean_object* v_a_591_, lean_object* v_a_592_){
_start:
{
lean_object* v___x_593_; lean_object* v___x_594_; uint8_t v___x_595_; 
v___x_593_ = lean_box(0);
v___x_594_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__1));
lean_inc(v_x_590_);
v___x_595_ = l_Lean_Syntax_isOfKind(v_x_590_, v___x_594_);
if (v___x_595_ == 0)
{
lean_object* v___x_596_; lean_object* v___x_597_; 
lean_dec(v_x_590_);
v___x_596_ = lean_box(1);
v___x_597_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_597_, 0, v___x_596_);
lean_ctor_set(v___x_597_, 1, v_a_592_);
return v___x_597_;
}
else
{
lean_object* v_quotContext_598_; lean_object* v_currMacroScope_599_; lean_object* v_ref_600_; lean_object* v___x_601_; lean_object* v___x_602_; uint8_t v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; lean_object* v___x_624_; lean_object* v___x_625_; lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; lean_object* v___x_656_; lean_object* v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v___x_661_; lean_object* v___x_662_; lean_object* v___x_663_; 
v_quotContext_598_ = lean_ctor_get(v_a_591_, 1);
v_currMacroScope_599_ = lean_ctor_get(v_a_591_, 2);
v_ref_600_ = lean_ctor_get(v_a_591_, 5);
v___x_601_ = lean_unsigned_to_nat(1u);
v___x_602_ = l_Lean_Syntax_getArg(v_x_590_, v___x_601_);
lean_dec(v_x_590_);
v___x_603_ = 0;
v___x_604_ = l_Lean_SourceInfo_fromRef(v_ref_600_, v___x_603_);
v___x_605_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4));
v___x_606_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__1);
v___x_607_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__2));
lean_inc_n(v_currMacroScope_599_, 8);
lean_inc_n(v_quotContext_598_, 8);
v___x_608_ = l_Lean_addMacroScope(v_quotContext_598_, v___x_607_, v_currMacroScope_599_);
v___x_609_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__5));
lean_inc_n(v___x_604_, 19);
v___x_610_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_610_, 0, v___x_604_);
lean_ctor_set(v___x_610_, 1, v___x_606_);
lean_ctor_set(v___x_610_, 2, v___x_608_);
lean_ctor_set(v___x_610_, 3, v___x_609_);
v___x_611_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__12));
v___x_612_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14));
v___x_613_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16));
v___x_614_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__17));
v___x_615_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_615_, 0, v___x_604_);
lean_ctor_set(v___x_615_, 1, v___x_614_);
v___x_616_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__19));
v___x_617_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21);
v___x_618_ = l_Lean_addMacroScope(v_quotContext_598_, v___x_593_, v_currMacroScope_599_);
v___x_619_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__36));
v___x_620_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_620_, 0, v___x_604_);
lean_ctor_set(v___x_620_, 1, v___x_617_);
lean_ctor_set(v___x_620_, 2, v___x_618_);
lean_ctor_set(v___x_620_, 3, v___x_619_);
v___x_621_ = l_Lean_Syntax_node1(v___x_604_, v___x_616_, v___x_620_);
v___x_622_ = l_Lean_Syntax_node2(v___x_604_, v___x_613_, v___x_615_, v___x_621_);
v___x_623_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38);
v___x_624_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__39));
v___x_625_ = l_Lean_addMacroScope(v_quotContext_598_, v___x_624_, v_currMacroScope_599_);
v___x_626_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__42));
v___x_627_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_627_, 0, v___x_604_);
lean_ctor_set(v___x_627_, 1, v___x_623_);
lean_ctor_set(v___x_627_, 2, v___x_625_);
lean_ctor_set(v___x_627_, 3, v___x_626_);
v___x_628_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44);
v___x_629_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__45));
v___x_630_ = l_Lean_addMacroScope(v_quotContext_598_, v___x_629_, v_currMacroScope_599_);
v___x_631_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__62));
v___x_632_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_632_, 0, v___x_604_);
lean_ctor_set(v___x_632_, 1, v___x_628_);
lean_ctor_set(v___x_632_, 2, v___x_630_);
lean_ctor_set(v___x_632_, 3, v___x_631_);
v___x_633_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64);
v___x_634_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__65));
v___x_635_ = l_Lean_addMacroScope(v_quotContext_598_, v___x_634_, v_currMacroScope_599_);
v___x_636_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__79));
v___x_637_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_637_, 0, v___x_604_);
lean_ctor_set(v___x_637_, 1, v___x_633_);
lean_ctor_set(v___x_637_, 2, v___x_635_);
lean_ctor_set(v___x_637_, 3, v___x_636_);
v___x_638_ = l_Lean_Syntax_node2(v___x_604_, v___x_611_, v___x_632_, v___x_637_);
v___x_639_ = l_Lean_Syntax_node2(v___x_604_, v___x_605_, v___x_627_, v___x_638_);
v___x_640_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__80));
v___x_641_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_641_, 0, v___x_604_);
lean_ctor_set(v___x_641_, 1, v___x_640_);
lean_inc_ref(v___x_641_);
lean_inc(v___x_622_);
v___x_642_ = l_Lean_Syntax_node3(v___x_604_, v___x_612_, v___x_622_, v___x_639_, v___x_641_);
v___x_643_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81);
v___x_644_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__82));
v___x_645_ = l_Lean_addMacroScope(v_quotContext_598_, v___x_644_, v_currMacroScope_599_);
v___x_646_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__96));
v___x_647_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_647_, 0, v___x_604_);
lean_ctor_set(v___x_647_, 1, v___x_643_);
lean_ctor_set(v___x_647_, 2, v___x_645_);
lean_ctor_set(v___x_647_, 3, v___x_646_);
v___x_648_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98);
v___x_649_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__99));
v___x_650_ = l_Lean_addMacroScope(v_quotContext_598_, v___x_649_, v_currMacroScope_599_);
v___x_651_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113);
v___x_652_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_652_, 0, v___x_604_);
lean_ctor_set(v___x_652_, 1, v___x_648_);
lean_ctor_set(v___x_652_, 2, v___x_650_);
lean_ctor_set(v___x_652_, 3, v___x_651_);
v___x_653_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__7, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__7_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__7);
v___x_654_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__8));
v___x_655_ = l_Lean_addMacroScope(v_quotContext_598_, v___x_654_, v_currMacroScope_599_);
v___x_656_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__11));
v___x_657_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_657_, 0, v___x_604_);
lean_ctor_set(v___x_657_, 1, v___x_653_);
lean_ctor_set(v___x_657_, 2, v___x_655_);
lean_ctor_set(v___x_657_, 3, v___x_656_);
v___x_658_ = l_Lean_Syntax_node1(v___x_604_, v___x_611_, v___x_602_);
v___x_659_ = l_Lean_Syntax_node2(v___x_604_, v___x_605_, v___x_657_, v___x_658_);
v___x_660_ = l_Lean_Syntax_node3(v___x_604_, v___x_612_, v___x_622_, v___x_659_, v___x_641_);
v___x_661_ = l_Lean_Syntax_node4(v___x_604_, v___x_611_, v___x_642_, v___x_647_, v___x_652_, v___x_660_);
v___x_662_ = l_Lean_Syntax_node2(v___x_604_, v___x_605_, v___x_610_, v___x_661_);
v___x_663_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_663_, 0, v___x_662_);
lean_ctor_set(v___x_663_, 1, v_a_592_);
return v___x_663_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___boxed(lean_object* v_x_664_, lean_object* v_a_665_, lean_object* v_a_666_){
_start:
{
lean_object* v_res_667_; 
v_res_667_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1(v_x_664_, v_a_665_, v_a_666_);
lean_dec_ref(v_a_665_);
return v_res_667_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__1(lean_object* v_x_668_, lean_object* v_a_669_, lean_object* v_a_670_){
_start:
{
lean_object* v___x_671_; uint8_t v___x_672_; 
v___x_671_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4));
lean_inc(v_x_668_);
v___x_672_ = l_Lean_Syntax_isOfKind(v_x_668_, v___x_671_);
if (v___x_672_ == 0)
{
lean_object* v___x_673_; lean_object* v___x_674_; 
lean_dec(v_x_668_);
v___x_673_ = lean_box(0);
v___x_674_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_674_, 0, v___x_673_);
lean_ctor_set(v___x_674_, 1, v_a_670_);
return v___x_674_;
}
else
{
lean_object* v___x_675_; lean_object* v___x_676_; lean_object* v___x_677_; uint8_t v___x_678_; 
v___x_675_ = lean_unsigned_to_nat(0u);
v___x_676_ = l_Lean_Syntax_getArg(v_x_668_, v___x_675_);
v___x_677_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__1));
lean_inc(v___x_676_);
v___x_678_ = l_Lean_Syntax_isOfKind(v___x_676_, v___x_677_);
if (v___x_678_ == 0)
{
lean_object* v___x_679_; lean_object* v___x_680_; 
lean_dec(v___x_676_);
lean_dec(v_x_668_);
v___x_679_ = lean_box(0);
v___x_680_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_680_, 0, v___x_679_);
lean_ctor_set(v___x_680_, 1, v_a_670_);
return v___x_680_;
}
else
{
lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; uint8_t v___x_684_; 
v___x_681_ = lean_unsigned_to_nat(1u);
v___x_682_ = l_Lean_Syntax_getArg(v_x_668_, v___x_681_);
lean_dec(v_x_668_);
v___x_683_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_682_);
v___x_684_ = l_Lean_Syntax_matchesNull(v___x_682_, v___x_683_);
if (v___x_684_ == 0)
{
lean_object* v___x_685_; lean_object* v___x_686_; 
lean_dec(v___x_682_);
lean_dec(v___x_676_);
v___x_685_ = lean_box(0);
v___x_686_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_686_, 0, v___x_685_);
lean_ctor_set(v___x_686_, 1, v_a_670_);
return v___x_686_;
}
else
{
lean_object* v___x_687_; uint8_t v___x_688_; 
v___x_687_ = l_Lean_Syntax_getArg(v___x_682_, v___x_675_);
lean_inc(v___x_687_);
v___x_688_ = l_Lean_Syntax_isOfKind(v___x_687_, v___x_671_);
if (v___x_688_ == 0)
{
lean_object* v___x_689_; lean_object* v___x_690_; 
lean_dec(v___x_687_);
lean_dec(v___x_682_);
lean_dec(v___x_676_);
v___x_689_ = lean_box(0);
v___x_690_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_690_, 0, v___x_689_);
lean_ctor_set(v___x_690_, 1, v_a_670_);
return v___x_690_;
}
else
{
lean_object* v___x_691_; lean_object* v___x_692_; uint8_t v___x_693_; 
v___x_691_ = l_Lean_Syntax_getArg(v___x_687_, v___x_675_);
v___x_692_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__39));
v___x_693_ = l_Lean_Syntax_matchesIdent(v___x_691_, v___x_692_);
lean_dec(v___x_691_);
if (v___x_693_ == 0)
{
lean_object* v___x_694_; lean_object* v___x_695_; 
lean_dec(v___x_687_);
lean_dec(v___x_682_);
lean_dec(v___x_676_);
v___x_694_ = lean_box(0);
v___x_695_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_695_, 0, v___x_694_);
lean_ctor_set(v___x_695_, 1, v_a_670_);
return v___x_695_;
}
else
{
lean_object* v___x_696_; lean_object* v___x_697_; uint8_t v___x_698_; 
v___x_696_ = l_Lean_Syntax_getArg(v___x_687_, v___x_681_);
lean_dec(v___x_687_);
v___x_697_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_696_);
v___x_698_ = l_Lean_Syntax_matchesNull(v___x_696_, v___x_697_);
if (v___x_698_ == 0)
{
lean_object* v___x_699_; lean_object* v___x_700_; 
lean_dec(v___x_696_);
lean_dec(v___x_682_);
lean_dec(v___x_676_);
v___x_699_ = lean_box(0);
v___x_700_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_700_, 0, v___x_699_);
lean_ctor_set(v___x_700_, 1, v_a_670_);
return v___x_700_;
}
else
{
lean_object* v___x_701_; lean_object* v___x_702_; uint8_t v___x_703_; 
v___x_701_ = l_Lean_Syntax_getArg(v___x_696_, v___x_675_);
v___x_702_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__45));
v___x_703_ = l_Lean_Syntax_matchesIdent(v___x_701_, v___x_702_);
lean_dec(v___x_701_);
if (v___x_703_ == 0)
{
lean_object* v___x_704_; lean_object* v___x_705_; 
lean_dec(v___x_696_);
lean_dec(v___x_682_);
lean_dec(v___x_676_);
v___x_704_ = lean_box(0);
v___x_705_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_705_, 0, v___x_704_);
lean_ctor_set(v___x_705_, 1, v_a_670_);
return v___x_705_;
}
else
{
lean_object* v___x_706_; lean_object* v___x_707_; uint8_t v___x_708_; 
v___x_706_ = l_Lean_Syntax_getArg(v___x_696_, v___x_681_);
lean_dec(v___x_696_);
v___x_707_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__65));
v___x_708_ = l_Lean_Syntax_matchesIdent(v___x_706_, v___x_707_);
lean_dec(v___x_706_);
if (v___x_708_ == 0)
{
lean_object* v___x_709_; lean_object* v___x_710_; 
lean_dec(v___x_682_);
lean_dec(v___x_676_);
v___x_709_ = lean_box(0);
v___x_710_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_710_, 0, v___x_709_);
lean_ctor_set(v___x_710_, 1, v_a_670_);
return v___x_710_;
}
else
{
lean_object* v___x_711_; lean_object* v___x_712_; uint8_t v___x_713_; 
v___x_711_ = l_Lean_Syntax_getArg(v___x_682_, v___x_681_);
v___x_712_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__82));
v___x_713_ = l_Lean_Syntax_matchesIdent(v___x_711_, v___x_712_);
lean_dec(v___x_711_);
if (v___x_713_ == 0)
{
lean_object* v___x_714_; lean_object* v___x_715_; 
lean_dec(v___x_682_);
lean_dec(v___x_676_);
v___x_714_ = lean_box(0);
v___x_715_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_715_, 0, v___x_714_);
lean_ctor_set(v___x_715_, 1, v_a_670_);
return v___x_715_;
}
else
{
lean_object* v___x_716_; lean_object* v___x_717_; uint8_t v___x_718_; 
v___x_716_ = l_Lean_Syntax_getArg(v___x_682_, v___x_697_);
v___x_717_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__99));
v___x_718_ = l_Lean_Syntax_matchesIdent(v___x_716_, v___x_717_);
lean_dec(v___x_716_);
if (v___x_718_ == 0)
{
lean_object* v___x_719_; lean_object* v___x_720_; 
lean_dec(v___x_682_);
lean_dec(v___x_676_);
v___x_719_ = lean_box(0);
v___x_720_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_720_, 0, v___x_719_);
lean_ctor_set(v___x_720_, 1, v_a_670_);
return v___x_720_;
}
else
{
lean_object* v___x_721_; lean_object* v___x_722_; uint8_t v___x_723_; 
v___x_721_ = lean_unsigned_to_nat(3u);
v___x_722_ = l_Lean_Syntax_getArg(v___x_682_, v___x_721_);
lean_dec(v___x_682_);
lean_inc(v___x_722_);
v___x_723_ = l_Lean_Syntax_isOfKind(v___x_722_, v___x_671_);
if (v___x_723_ == 0)
{
lean_object* v___x_724_; lean_object* v___x_725_; 
lean_dec(v___x_722_);
lean_dec(v___x_676_);
v___x_724_ = lean_box(0);
v___x_725_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_725_, 0, v___x_724_);
lean_ctor_set(v___x_725_, 1, v_a_670_);
return v___x_725_;
}
else
{
lean_object* v___x_726_; lean_object* v___x_727_; uint8_t v___x_728_; 
v___x_726_ = l_Lean_Syntax_getArg(v___x_722_, v___x_675_);
v___x_727_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__8));
v___x_728_ = l_Lean_Syntax_matchesIdent(v___x_726_, v___x_727_);
lean_dec(v___x_726_);
if (v___x_728_ == 0)
{
lean_object* v___x_729_; lean_object* v___x_730_; 
lean_dec(v___x_722_);
lean_dec(v___x_676_);
v___x_729_ = lean_box(0);
v___x_730_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_730_, 0, v___x_729_);
lean_ctor_set(v___x_730_, 1, v_a_670_);
return v___x_730_;
}
else
{
lean_object* v___x_731_; uint8_t v___x_732_; 
v___x_731_ = l_Lean_Syntax_getArg(v___x_722_, v___x_681_);
lean_dec(v___x_722_);
lean_inc(v___x_731_);
v___x_732_ = l_Lean_Syntax_matchesNull(v___x_731_, v___x_681_);
if (v___x_732_ == 0)
{
lean_object* v___x_733_; lean_object* v___x_734_; 
lean_dec(v___x_731_);
lean_dec(v___x_676_);
v___x_733_ = lean_box(0);
v___x_734_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_734_, 0, v___x_733_);
lean_ctor_set(v___x_734_, 1, v_a_670_);
return v___x_734_;
}
else
{
lean_object* v___x_735_; lean_object* v_ref_736_; uint8_t v___x_737_; lean_object* v___x_738_; lean_object* v___x_739_; lean_object* v___x_740_; lean_object* v___x_741_; lean_object* v___x_742_; lean_object* v___x_743_; 
v___x_735_ = l_Lean_Syntax_getArg(v___x_731_, v___x_675_);
lean_dec(v___x_731_);
v_ref_736_ = l_Lean_replaceRef(v___x_676_, v_a_669_);
lean_dec(v___x_676_);
v___x_737_ = 0;
v___x_738_ = l_Lean_SourceInfo_fromRef(v_ref_736_, v___x_737_);
lean_dec(v_ref_736_);
v___x_739_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__1));
v___x_740_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPX___00__closed__4));
lean_inc(v___x_738_);
v___x_741_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_741_, 0, v___x_738_);
lean_ctor_set(v___x_741_, 1, v___x_740_);
v___x_742_ = l_Lean_Syntax_node2(v___x_738_, v___x_739_, v___x_741_, v___x_735_);
v___x_743_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_743_, 0, v___x_742_);
lean_ctor_set(v___x_743_, 1, v_a_670_);
return v___x_743_;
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
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__1___boxed(lean_object* v_x_744_, lean_object* v_a_745_, lean_object* v_a_746_){
_start:
{
lean_object* v_res_747_; 
v_res_747_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__1(v_x_744_, v_a_745_, v_a_746_);
lean_dec(v_a_745_);
return v_res_747_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__1(void){
_start:
{
lean_object* v___x_765_; lean_object* v___x_766_; 
v___x_765_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__0));
v___x_766_ = l_String_toRawSubstring_x27(v___x_765_);
return v___x_766_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1(lean_object* v_x_779_, lean_object* v_a_780_, lean_object* v_a_781_){
_start:
{
lean_object* v___x_782_; lean_object* v___x_783_; uint8_t v___x_784_; 
v___x_782_ = lean_box(0);
v___x_783_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__1));
lean_inc(v_x_779_);
v___x_784_ = l_Lean_Syntax_isOfKind(v_x_779_, v___x_783_);
if (v___x_784_ == 0)
{
lean_object* v___x_785_; lean_object* v___x_786_; 
lean_dec(v_x_779_);
v___x_785_ = lean_box(1);
v___x_786_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_786_, 0, v___x_785_);
lean_ctor_set(v___x_786_, 1, v_a_781_);
return v___x_786_;
}
else
{
lean_object* v_quotContext_787_; lean_object* v_currMacroScope_788_; lean_object* v_ref_789_; lean_object* v___x_790_; lean_object* v___x_791_; uint8_t v___x_792_; lean_object* v___x_793_; lean_object* v___x_794_; lean_object* v___x_795_; lean_object* v___x_796_; lean_object* v___x_797_; lean_object* v___x_798_; lean_object* v___x_799_; lean_object* v___x_800_; lean_object* v___x_801_; lean_object* v___x_802_; lean_object* v___x_803_; lean_object* v___x_804_; lean_object* v___x_805_; lean_object* v___x_806_; lean_object* v___x_807_; lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; lean_object* v___x_811_; lean_object* v___x_812_; lean_object* v___x_813_; lean_object* v___x_814_; lean_object* v___x_815_; lean_object* v___x_816_; lean_object* v___x_817_; lean_object* v___x_818_; lean_object* v___x_819_; lean_object* v___x_820_; lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; lean_object* v___x_824_; lean_object* v___x_825_; lean_object* v___x_826_; lean_object* v___x_827_; lean_object* v___x_828_; lean_object* v___x_829_; lean_object* v___x_830_; lean_object* v___x_831_; lean_object* v___x_832_; lean_object* v___x_833_; lean_object* v___x_834_; lean_object* v___x_835_; lean_object* v___x_836_; lean_object* v___x_837_; lean_object* v___x_838_; lean_object* v___x_839_; lean_object* v___x_840_; lean_object* v___x_841_; lean_object* v___x_842_; lean_object* v___x_843_; lean_object* v___x_844_; lean_object* v___x_845_; lean_object* v___x_846_; lean_object* v___x_847_; lean_object* v___x_848_; lean_object* v___x_849_; lean_object* v___x_850_; lean_object* v___x_851_; lean_object* v___x_852_; 
v_quotContext_787_ = lean_ctor_get(v_a_780_, 1);
v_currMacroScope_788_ = lean_ctor_get(v_a_780_, 2);
v_ref_789_ = lean_ctor_get(v_a_780_, 5);
v___x_790_ = lean_unsigned_to_nat(1u);
v___x_791_ = l_Lean_Syntax_getArg(v_x_779_, v___x_790_);
lean_dec(v_x_779_);
v___x_792_ = 0;
v___x_793_ = l_Lean_SourceInfo_fromRef(v_ref_789_, v___x_792_);
v___x_794_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4));
v___x_795_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__1);
v___x_796_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__2));
lean_inc_n(v_currMacroScope_788_, 8);
lean_inc_n(v_quotContext_787_, 8);
v___x_797_ = l_Lean_addMacroScope(v_quotContext_787_, v___x_796_, v_currMacroScope_788_);
v___x_798_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPX____1___closed__5));
lean_inc_n(v___x_793_, 19);
v___x_799_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_799_, 0, v___x_793_);
lean_ctor_set(v___x_799_, 1, v___x_795_);
lean_ctor_set(v___x_799_, 2, v___x_797_);
lean_ctor_set(v___x_799_, 3, v___x_798_);
v___x_800_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__12));
v___x_801_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__14));
v___x_802_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__16));
v___x_803_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__17));
v___x_804_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_804_, 0, v___x_793_);
lean_ctor_set(v___x_804_, 1, v___x_803_);
v___x_805_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__19));
v___x_806_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__21);
v___x_807_ = l_Lean_addMacroScope(v_quotContext_787_, v___x_782_, v_currMacroScope_788_);
v___x_808_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__36));
v___x_809_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_809_, 0, v___x_793_);
lean_ctor_set(v___x_809_, 1, v___x_806_);
lean_ctor_set(v___x_809_, 2, v___x_807_);
lean_ctor_set(v___x_809_, 3, v___x_808_);
v___x_810_ = l_Lean_Syntax_node1(v___x_793_, v___x_805_, v___x_809_);
v___x_811_ = l_Lean_Syntax_node2(v___x_793_, v___x_802_, v___x_804_, v___x_810_);
v___x_812_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__38);
v___x_813_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__39));
v___x_814_ = l_Lean_addMacroScope(v_quotContext_787_, v___x_813_, v_currMacroScope_788_);
v___x_815_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__42));
v___x_816_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_816_, 0, v___x_793_);
lean_ctor_set(v___x_816_, 1, v___x_812_);
lean_ctor_set(v___x_816_, 2, v___x_814_);
lean_ctor_set(v___x_816_, 3, v___x_815_);
v___x_817_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__44);
v___x_818_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__45));
v___x_819_ = l_Lean_addMacroScope(v_quotContext_787_, v___x_818_, v_currMacroScope_788_);
v___x_820_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__62));
v___x_821_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_821_, 0, v___x_793_);
lean_ctor_set(v___x_821_, 1, v___x_817_);
lean_ctor_set(v___x_821_, 2, v___x_819_);
lean_ctor_set(v___x_821_, 3, v___x_820_);
v___x_822_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__64);
v___x_823_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__65));
v___x_824_ = l_Lean_addMacroScope(v_quotContext_787_, v___x_823_, v_currMacroScope_788_);
v___x_825_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__79));
v___x_826_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_826_, 0, v___x_793_);
lean_ctor_set(v___x_826_, 1, v___x_822_);
lean_ctor_set(v___x_826_, 2, v___x_824_);
lean_ctor_set(v___x_826_, 3, v___x_825_);
v___x_827_ = l_Lean_Syntax_node2(v___x_793_, v___x_800_, v___x_821_, v___x_826_);
v___x_828_ = l_Lean_Syntax_node2(v___x_793_, v___x_794_, v___x_816_, v___x_827_);
v___x_829_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__80));
v___x_830_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_830_, 0, v___x_793_);
lean_ctor_set(v___x_830_, 1, v___x_829_);
lean_inc_ref(v___x_830_);
lean_inc(v___x_811_);
v___x_831_ = l_Lean_Syntax_node3(v___x_793_, v___x_801_, v___x_811_, v___x_828_, v___x_830_);
v___x_832_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__81);
v___x_833_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__82));
v___x_834_ = l_Lean_addMacroScope(v_quotContext_787_, v___x_833_, v_currMacroScope_788_);
v___x_835_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__96));
v___x_836_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_836_, 0, v___x_793_);
lean_ctor_set(v___x_836_, 1, v___x_832_);
lean_ctor_set(v___x_836_, 2, v___x_834_);
lean_ctor_set(v___x_836_, 3, v___x_835_);
v___x_837_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__98);
v___x_838_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__99));
v___x_839_ = l_Lean_addMacroScope(v_quotContext_787_, v___x_838_, v_currMacroScope_788_);
v___x_840_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__113);
v___x_841_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_841_, 0, v___x_793_);
lean_ctor_set(v___x_841_, 1, v___x_837_);
lean_ctor_set(v___x_841_, 2, v___x_839_);
lean_ctor_set(v___x_841_, 3, v___x_840_);
v___x_842_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__1);
v___x_843_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__2));
v___x_844_ = l_Lean_addMacroScope(v_quotContext_787_, v___x_843_, v_currMacroScope_788_);
v___x_845_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__5));
v___x_846_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_846_, 0, v___x_793_);
lean_ctor_set(v___x_846_, 1, v___x_842_);
lean_ctor_set(v___x_846_, 2, v___x_844_);
lean_ctor_set(v___x_846_, 3, v___x_845_);
v___x_847_ = l_Lean_Syntax_node1(v___x_793_, v___x_800_, v___x_791_);
v___x_848_ = l_Lean_Syntax_node2(v___x_793_, v___x_794_, v___x_846_, v___x_847_);
v___x_849_ = l_Lean_Syntax_node3(v___x_793_, v___x_801_, v___x_811_, v___x_848_, v___x_830_);
v___x_850_ = l_Lean_Syntax_node4(v___x_793_, v___x_800_, v___x_831_, v___x_836_, v___x_841_, v___x_849_);
v___x_851_ = l_Lean_Syntax_node2(v___x_793_, v___x_794_, v___x_799_, v___x_850_);
v___x_852_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_852_, 0, v___x_851_);
lean_ctor_set(v___x_852_, 1, v_a_781_);
return v___x_852_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___boxed(lean_object* v_x_853_, lean_object* v_a_854_, lean_object* v_a_855_){
_start:
{
lean_object* v_res_856_; 
v_res_856_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1(v_x_853_, v_a_854_, v_a_855_);
lean_dec_ref(v_a_854_);
return v_res_856_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__2(lean_object* v_x_857_, lean_object* v_a_858_, lean_object* v_a_859_){
_start:
{
lean_object* v___x_860_; uint8_t v___x_861_; 
v___x_860_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__4));
lean_inc(v_x_857_);
v___x_861_ = l_Lean_Syntax_isOfKind(v_x_857_, v___x_860_);
if (v___x_861_ == 0)
{
lean_object* v___x_862_; lean_object* v___x_863_; 
lean_dec(v_x_857_);
v___x_862_ = lean_box(0);
v___x_863_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_863_, 0, v___x_862_);
lean_ctor_set(v___x_863_, 1, v_a_859_);
return v___x_863_;
}
else
{
lean_object* v___x_864_; lean_object* v___x_865_; lean_object* v___x_866_; uint8_t v___x_867_; 
v___x_864_ = lean_unsigned_to_nat(0u);
v___x_865_ = l_Lean_Syntax_getArg(v_x_857_, v___x_864_);
v___x_866_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__qd__1___closed__1));
lean_inc(v___x_865_);
v___x_867_ = l_Lean_Syntax_isOfKind(v___x_865_, v___x_866_);
if (v___x_867_ == 0)
{
lean_object* v___x_868_; lean_object* v___x_869_; 
lean_dec(v___x_865_);
lean_dec(v_x_857_);
v___x_868_ = lean_box(0);
v___x_869_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_869_, 0, v___x_868_);
lean_ctor_set(v___x_869_, 1, v_a_859_);
return v___x_869_;
}
else
{
lean_object* v___x_870_; lean_object* v___x_871_; lean_object* v___x_872_; uint8_t v___x_873_; 
v___x_870_ = lean_unsigned_to_nat(1u);
v___x_871_ = l_Lean_Syntax_getArg(v_x_857_, v___x_870_);
lean_dec(v_x_857_);
v___x_872_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_871_);
v___x_873_ = l_Lean_Syntax_matchesNull(v___x_871_, v___x_872_);
if (v___x_873_ == 0)
{
lean_object* v___x_874_; lean_object* v___x_875_; 
lean_dec(v___x_871_);
lean_dec(v___x_865_);
v___x_874_ = lean_box(0);
v___x_875_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_875_, 0, v___x_874_);
lean_ctor_set(v___x_875_, 1, v_a_859_);
return v___x_875_;
}
else
{
lean_object* v___x_876_; uint8_t v___x_877_; 
v___x_876_ = l_Lean_Syntax_getArg(v___x_871_, v___x_864_);
lean_inc(v___x_876_);
v___x_877_ = l_Lean_Syntax_isOfKind(v___x_876_, v___x_860_);
if (v___x_877_ == 0)
{
lean_object* v___x_878_; lean_object* v___x_879_; 
lean_dec(v___x_876_);
lean_dec(v___x_871_);
lean_dec(v___x_865_);
v___x_878_ = lean_box(0);
v___x_879_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_879_, 0, v___x_878_);
lean_ctor_set(v___x_879_, 1, v_a_859_);
return v___x_879_;
}
else
{
lean_object* v___x_880_; lean_object* v___x_881_; uint8_t v___x_882_; 
v___x_880_ = l_Lean_Syntax_getArg(v___x_876_, v___x_864_);
v___x_881_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__39));
v___x_882_ = l_Lean_Syntax_matchesIdent(v___x_880_, v___x_881_);
lean_dec(v___x_880_);
if (v___x_882_ == 0)
{
lean_object* v___x_883_; lean_object* v___x_884_; 
lean_dec(v___x_876_);
lean_dec(v___x_871_);
lean_dec(v___x_865_);
v___x_883_ = lean_box(0);
v___x_884_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_884_, 0, v___x_883_);
lean_ctor_set(v___x_884_, 1, v_a_859_);
return v___x_884_;
}
else
{
lean_object* v___x_885_; lean_object* v___x_886_; uint8_t v___x_887_; 
v___x_885_ = l_Lean_Syntax_getArg(v___x_876_, v___x_870_);
lean_dec(v___x_876_);
v___x_886_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_885_);
v___x_887_ = l_Lean_Syntax_matchesNull(v___x_885_, v___x_886_);
if (v___x_887_ == 0)
{
lean_object* v___x_888_; lean_object* v___x_889_; 
lean_dec(v___x_885_);
lean_dec(v___x_871_);
lean_dec(v___x_865_);
v___x_888_ = lean_box(0);
v___x_889_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_889_, 0, v___x_888_);
lean_ctor_set(v___x_889_, 1, v_a_859_);
return v___x_889_;
}
else
{
lean_object* v___x_890_; lean_object* v___x_891_; uint8_t v___x_892_; 
v___x_890_ = l_Lean_Syntax_getArg(v___x_885_, v___x_864_);
v___x_891_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__45));
v___x_892_ = l_Lean_Syntax_matchesIdent(v___x_890_, v___x_891_);
lean_dec(v___x_890_);
if (v___x_892_ == 0)
{
lean_object* v___x_893_; lean_object* v___x_894_; 
lean_dec(v___x_885_);
lean_dec(v___x_871_);
lean_dec(v___x_865_);
v___x_893_ = lean_box(0);
v___x_894_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_894_, 0, v___x_893_);
lean_ctor_set(v___x_894_, 1, v_a_859_);
return v___x_894_;
}
else
{
lean_object* v___x_895_; lean_object* v___x_896_; uint8_t v___x_897_; 
v___x_895_ = l_Lean_Syntax_getArg(v___x_885_, v___x_870_);
lean_dec(v___x_885_);
v___x_896_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__65));
v___x_897_ = l_Lean_Syntax_matchesIdent(v___x_895_, v___x_896_);
lean_dec(v___x_895_);
if (v___x_897_ == 0)
{
lean_object* v___x_898_; lean_object* v___x_899_; 
lean_dec(v___x_871_);
lean_dec(v___x_865_);
v___x_898_ = lean_box(0);
v___x_899_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_899_, 0, v___x_898_);
lean_ctor_set(v___x_899_, 1, v_a_859_);
return v___x_899_;
}
else
{
lean_object* v___x_900_; lean_object* v___x_901_; uint8_t v___x_902_; 
v___x_900_ = l_Lean_Syntax_getArg(v___x_871_, v___x_870_);
v___x_901_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__82));
v___x_902_ = l_Lean_Syntax_matchesIdent(v___x_900_, v___x_901_);
lean_dec(v___x_900_);
if (v___x_902_ == 0)
{
lean_object* v___x_903_; lean_object* v___x_904_; 
lean_dec(v___x_871_);
lean_dec(v___x_865_);
v___x_903_ = lean_box(0);
v___x_904_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_904_, 0, v___x_903_);
lean_ctor_set(v___x_904_, 1, v_a_859_);
return v___x_904_;
}
else
{
lean_object* v___x_905_; lean_object* v___x_906_; uint8_t v___x_907_; 
v___x_905_ = l_Lean_Syntax_getArg(v___x_871_, v___x_886_);
v___x_906_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termQ__1___closed__99));
v___x_907_ = l_Lean_Syntax_matchesIdent(v___x_905_, v___x_906_);
lean_dec(v___x_905_);
if (v___x_907_ == 0)
{
lean_object* v___x_908_; lean_object* v___x_909_; 
lean_dec(v___x_871_);
lean_dec(v___x_865_);
v___x_908_ = lean_box(0);
v___x_909_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_909_, 0, v___x_908_);
lean_ctor_set(v___x_909_, 1, v_a_859_);
return v___x_909_;
}
else
{
lean_object* v___x_910_; lean_object* v___x_911_; uint8_t v___x_912_; 
v___x_910_ = lean_unsigned_to_nat(3u);
v___x_911_ = l_Lean_Syntax_getArg(v___x_871_, v___x_910_);
lean_dec(v___x_871_);
lean_inc(v___x_911_);
v___x_912_ = l_Lean_Syntax_isOfKind(v___x_911_, v___x_860_);
if (v___x_912_ == 0)
{
lean_object* v___x_913_; lean_object* v___x_914_; 
lean_dec(v___x_911_);
lean_dec(v___x_865_);
v___x_913_ = lean_box(0);
v___x_914_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_914_, 0, v___x_913_);
lean_ctor_set(v___x_914_, 1, v_a_859_);
return v___x_914_;
}
else
{
lean_object* v___x_915_; lean_object* v___x_916_; uint8_t v___x_917_; 
v___x_915_ = l_Lean_Syntax_getArg(v___x_911_, v___x_864_);
v___x_916_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______macroRules____private__TensorEngine__Proofs__Programs__General__X__Umat__0__TensorEngine__Programs__GenX__termPY____1___closed__2));
v___x_917_ = l_Lean_Syntax_matchesIdent(v___x_915_, v___x_916_);
lean_dec(v___x_915_);
if (v___x_917_ == 0)
{
lean_object* v___x_918_; lean_object* v___x_919_; 
lean_dec(v___x_911_);
lean_dec(v___x_865_);
v___x_918_ = lean_box(0);
v___x_919_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_919_, 0, v___x_918_);
lean_ctor_set(v___x_919_, 1, v_a_859_);
return v___x_919_;
}
else
{
lean_object* v___x_920_; uint8_t v___x_921_; 
v___x_920_ = l_Lean_Syntax_getArg(v___x_911_, v___x_870_);
lean_dec(v___x_911_);
lean_inc(v___x_920_);
v___x_921_ = l_Lean_Syntax_matchesNull(v___x_920_, v___x_870_);
if (v___x_921_ == 0)
{
lean_object* v___x_922_; lean_object* v___x_923_; 
lean_dec(v___x_920_);
lean_dec(v___x_865_);
v___x_922_ = lean_box(0);
v___x_923_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_923_, 0, v___x_922_);
lean_ctor_set(v___x_923_, 1, v_a_859_);
return v___x_923_;
}
else
{
lean_object* v___x_924_; lean_object* v_ref_925_; uint8_t v___x_926_; lean_object* v___x_927_; lean_object* v___x_928_; lean_object* v___x_929_; lean_object* v___x_930_; lean_object* v___x_931_; lean_object* v___x_932_; 
v___x_924_ = l_Lean_Syntax_getArg(v___x_920_, v___x_864_);
lean_dec(v___x_920_);
v_ref_925_ = l_Lean_replaceRef(v___x_865_, v_a_858_);
lean_dec(v___x_865_);
v___x_926_ = 0;
v___x_927_ = l_Lean_SourceInfo_fromRef(v_ref_925_, v___x_926_);
lean_dec(v_ref_925_);
v___x_928_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__1));
v___x_929_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX_termPY___00__closed__2));
lean_inc(v___x_927_);
v___x_930_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_930_, 0, v___x_927_);
lean_ctor_set(v___x_930_, 1, v___x_929_);
v___x_931_ = l_Lean_Syntax_node2(v___x_927_, v___x_928_, v___x_930_, v___x_924_);
v___x_932_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_932_, 0, v___x_931_);
lean_ctor_set(v___x_932_, 1, v_a_859_);
return v___x_932_;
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
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__2___boxed(lean_object* v_x_933_, lean_object* v_a_934_, lean_object* v_a_935_){
_start:
{
lean_object* v_res_936_; 
v_res_936_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_General_X_Umat_0__TensorEngine_Programs_GenX___aux__TensorEngine__Proofs__Programs__General__X__Umat______unexpand__TensorEngine__Programs__GenX__piPerp__2(v_x_933_, v_a_934_, v_a_935_);
lean_dec(v_a_934_);
return v_res_936_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Probability_Moments_Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Split(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Answers(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Umat(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_Split(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_Answers(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
