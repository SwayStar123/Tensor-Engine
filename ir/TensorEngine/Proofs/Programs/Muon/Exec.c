// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Muon.Exec
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.Proofs.Programs.Muon.Rows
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
lean_object* l_Lean_Name_mkStr5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesNull(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesIdent(lean_object*, lean_object*);
lean_object* l_Lean_replaceRef(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(192, 30, 155, 253, 35, 201, 100, 47)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Muon"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(124, 32, 173, 11, 204, 237, 185, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__9_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Exec"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__9_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(45, 85, 73, 133, 193, 184, 83, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__11_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(24, 79, 225, 12, 68, 19, 208, 12)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(175, 147, 30, 205, 201, 219, 238, 151)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(236, 221, 139, 124, 195, 61, 142, 28)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__14_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "GenX"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__14_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value),LEAN_SCALAR_PTR_LITERAL(187, 50, 188, 134, 70, 97, 72, 196)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(195, 181, 203, 6, 141, 145, 82, 195)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termRW"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__18_value),LEAN_SCALAR_PTR_LITERAL(243, 76, 56, 238, 133, 138, 244, 64)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__19_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "RW"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__20_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__19_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__21_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__22_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__22_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "muRw"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__5_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__6;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(98, 182, 61, 56, 130, 207, 229, 64)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(0, 101, 24, 148, 149, 100, 205, 106)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(245, 66, 55, 46, 196, 219, 34, 5)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "T"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__13_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "_@"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(162, 71, 28, 251, 248, 83, 241, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(189, 99, 143, 131, 138, 134, 223, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__19_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(62, 235, 252, 79, 114, 232, 46, 200)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__20_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(177, 16, 56, 212, 90, 216, 214, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__21_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(65, 101, 221, 170, 127, 212, 189, 104)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__22_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(84, 208, 46, 211, 135, 234, 105, 106)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__23_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__23_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(60, 165, 252, 228, 158, 128, 120, 113)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__24_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "_hygCtx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__24_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(147, 84, 59, 75, 187, 254, 145, 84)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__26_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "_hyg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__26_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(211, 139, 39, 107, 197, 249, 5, 83)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__28_value),((lean_object*)(((size_t)(59) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(4, 58, 14, 195, 73, 90, 43, 221)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__29_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__30_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__31_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "μ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__32_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__32_value),LEAN_SCALAR_PTR_LITERAL(149, 153, 119, 237, 51, 120, 116, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__32_value),LEAN_SCALAR_PTR_LITERAL(149, 153, 119, 237, 51, 120, 116, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__35_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(40, 39, 60, 161, 180, 210, 59, 252)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__36_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(191, 255, 230, 203, 21, 76, 76, 155)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__37_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(20, 244, 219, 244, 44, 70, 64, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__38_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__38_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(147, 1, 134, 64, 228, 82, 152, 107)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__39_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__39_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(203, 32, 35, 93, 73, 251, 255, 208)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__40 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__40_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__40_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(166, 227, 249, 234, 109, 141, 134, 229)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__41 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__41_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(150, 142, 84, 41, 108, 78, 244, 102)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__42_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(49, 111, 96, 134, 227, 232, 151, 253)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__43_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__43_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(201, 173, 78, 43, 72, 170, 65, 180)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__44 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__44_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__44_value),((lean_object*)(((size_t)(60) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(246, 156, 111, 158, 27, 115, 188, 99)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__45 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__45_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__45_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__46_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__46_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__47 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__47_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ks"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__48_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__48_value),LEAN_SCALAR_PTR_LITERAL(131, 160, 134, 125, 245, 22, 178, 187)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__48_value),LEAN_SCALAR_PTR_LITERAL(131, 160, 134, 125, 245, 22, 178, 187)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__51_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__51_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(246, 198, 208, 132, 156, 103, 85, 202)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__52 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__52_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__52_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(161, 243, 188, 159, 200, 132, 33, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__53_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(226, 90, 206, 253, 190, 26, 226, 237)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__54_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(197, 140, 36, 84, 81, 131, 170, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__55 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__55_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(189, 105, 246, 119, 226, 252, 15, 1)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__56 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__56_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__56_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(88, 110, 59, 139, 96, 120, 219, 9)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__57 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__57_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__57_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(64, 88, 18, 223, 3, 196, 81, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__58 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__58_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__58_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(23, 115, 235, 148, 61, 137, 90, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__59 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__59_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__59_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(255, 251, 208, 38, 68, 3, 218, 201)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__60 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__60_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__60_value),((lean_object*)(((size_t)(61) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(204, 166, 108, 110, 32, 84, 198, 60)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__61 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__61_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__62 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__62_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__62_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__63_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__64 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__64_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__64_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__66 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__66_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__66_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__68 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__68_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__69 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__69_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__69_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__70 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__70_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__71 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__71_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(0, 101, 24, 148, 149, 100, 205, 106)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__73_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__74 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__74_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Matrix"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__75 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__75_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__75_value),LEAN_SCALAR_PTR_LITERAL(214, 58, 148, 51, 223, 251, 16, 41)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__76 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__76_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__76_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__77 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__77_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Finset"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__78 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__78_value),LEAN_SCALAR_PTR_LITERAL(87, 75, 221, 45, 221, 79, 84, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__79 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__79_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__79_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__80 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__80_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__80_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__81 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__81_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__77_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__81_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__82 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__82_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__74_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__82_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__83 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__83_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "nzExec"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__84 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__84_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__84_value),LEAN_SCALAR_PTR_LITERAL(195, 227, 19, 154, 149, 143, 228, 122)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(0, 101, 24, 148, 149, 100, 205, 106)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__84_value),LEAN_SCALAR_PTR_LITERAL(60, 18, 1, 234, 125, 183, 214, 22)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__87_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__88 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__88_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__89_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__88_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__89 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__89_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 2, .m_data = "ε0"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__90 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__90_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__90_value),LEAN_SCALAR_PTR_LITERAL(30, 15, 3, 55, 161, 41, 99, 154)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__90_value),LEAN_SCALAR_PTR_LITERAL(30, 15, 3, 55, 161, 41, 99, 154)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__93 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__93_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__94_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__93_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(191, 122, 103, 72, 138, 194, 36, 38)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__94 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__94_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__95_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__94_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(36, 124, 7, 19, 168, 135, 58, 15)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__95 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__95_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__96_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__95_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(75, 183, 54, 116, 10, 41, 215, 82)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__96 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__96_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__97_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__96_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(184, 232, 49, 221, 150, 132, 145, 135)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__97 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__97_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__98_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__97_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(4, 151, 53, 184, 101, 66, 101, 113)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__98 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__98_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__99_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__98_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(213, 254, 227, 80, 71, 217, 182, 234)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__99 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__99_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__100_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__99_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(81, 207, 251, 158, 162, 151, 108, 173)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__100 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__100_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__101_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__100_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(50, 55, 41, 30, 114, 123, 90, 127)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__101 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__101_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__102_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__101_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(94, 255, 218, 193, 37, 182, 219, 25)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__102 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__102_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__103_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__102_value),((lean_object*)(((size_t)(67) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(183, 243, 177, 67, 3, 60, 152, 32)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__103 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__103_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__104_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__103_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__104 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__104_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__105_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__104_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__105 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__105_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__106_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__106 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__106_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__107_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "act"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__107 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__107_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__107_value),LEAN_SCALAR_PTR_LITERAL(124, 78, 98, 246, 138, 195, 132, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__110_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__107_value),LEAN_SCALAR_PTR_LITERAL(124, 78, 98, 246, 138, 195, 132, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__110 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__110_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__111_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__110_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(117, 148, 74, 90, 234, 131, 169, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__111 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__111_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__112_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__111_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(182, 216, 52, 31, 135, 50, 234, 216)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__112 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__112_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__113_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__112_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(81, 161, 148, 179, 210, 48, 146, 13)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__113 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__113_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__114_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__113_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(234, 167, 253, 134, 150, 134, 129, 27)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__114 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__114_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__115_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__114_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(158, 188, 35, 148, 8, 153, 51, 244)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__115 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__115_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__116_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__115_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(119, 73, 39, 183, 147, 13, 1, 197)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__116 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__116_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__117_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__116_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(155, 135, 2, 15, 145, 88, 79, 214)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__117 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__117_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__118_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__117_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(160, 207, 91, 165, 211, 240, 20, 59)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__118 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__118_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__119_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__118_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(4, 8, 192, 58, 185, 110, 3, 158)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__119 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__119_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__120_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__119_value),((lean_object*)(((size_t)(62) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(190, 114, 68, 145, 88, 168, 251, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__120 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__120_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__121_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__120_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__121 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__121_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__122_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__121_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__122 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__122_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__123_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "dact"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__123 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__123_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__123_value),LEAN_SCALAR_PTR_LITERAL(191, 220, 109, 17, 224, 235, 183, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__126_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__123_value),LEAN_SCALAR_PTR_LITERAL(191, 220, 109, 17, 224, 235, 183, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__126 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__126_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__127_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__126_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(74, 137, 230, 183, 144, 206, 65, 93)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__127 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__127_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__128_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__127_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(117, 206, 247, 83, 204, 166, 7, 126)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__128 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__128_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__129_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__128_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(38, 41, 11, 6, 151, 177, 144, 108)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__129 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__129_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__130_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__129_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(89, 243, 113, 174, 89, 247, 250, 41)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__130 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__130_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__131_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__130_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(57, 171, 106, 92, 215, 105, 126, 200)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__131 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__131_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__132_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__131_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(44, 224, 190, 241, 154, 62, 12, 254)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__132 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__132_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__133_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__132_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(68, 15, 24, 142, 177, 123, 220, 134)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__133 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__133_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__134_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__133_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(107, 32, 157, 129, 64, 83, 216, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__134 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__134_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__135_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__134_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(171, 48, 123, 77, 116, 183, 238, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__135 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__135_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__136_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__135_value),((lean_object*)(((size_t)(63) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(139, 6, 26, 223, 241, 181, 92, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__136 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__136_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__137_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__136_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__137 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__137_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__138_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__137_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__138 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__138_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__139_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "dl"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__139 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__139_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__139_value),LEAN_SCALAR_PTR_LITERAL(51, 69, 94, 51, 60, 38, 191, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__142_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__139_value),LEAN_SCALAR_PTR_LITERAL(51, 69, 94, 51, 60, 38, 191, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__142 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__142_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__143_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__142_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(198, 244, 12, 141, 254, 92, 7, 88)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__143 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__143_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__144_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__143_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(241, 178, 133, 170, 206, 162, 209, 27)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__144 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__144_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__145_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__144_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(82, 49, 55, 253, 195, 140, 14, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__145 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__145_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__146_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__145_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(85, 238, 166, 19, 65, 165, 213, 39)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__146 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__146_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__147_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__146_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(141, 66, 225, 54, 170, 122, 196, 40)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__147 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__147_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__148_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__147_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(104, 5, 25, 17, 244, 124, 44, 18)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__148 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__148_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__149_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__148_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(48, 45, 240, 106, 214, 94, 129, 213)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__149 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__149_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__150_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__149_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(231, 210, 103, 43, 1, 90, 205, 227)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__150 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__150_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__151_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__150_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(47, 162, 191, 235, 31, 102, 5, 57)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__151 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__151_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__152_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__151_value),((lean_object*)(((size_t)(64) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(93, 95, 240, 7, 103, 242, 14, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__152 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__152_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__153_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__152_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__153 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__153_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__154_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__153_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__154 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__154_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__155_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "η"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__155 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__155_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__155_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__158_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__155_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__158 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__158_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__159_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__158_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(192, 17, 190, 173, 88, 190, 17, 35)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__159 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__159_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__160_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__159_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(199, 64, 135, 92, 12, 140, 110, 247)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__160 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__160_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__161_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__160_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(108, 150, 5, 87, 17, 16, 170, 67)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__161 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__161_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__162_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__161_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(107, 137, 240, 174, 189, 21, 172, 80)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__162 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__162_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__163_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__162_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(179, 21, 199, 19, 247, 96, 183, 142)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__163 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__163_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__164_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__163_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(46, 207, 240, 219, 177, 218, 44, 144)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__164 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__164_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__165_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__164_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(110, 131, 186, 43, 130, 184, 212, 235)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__165 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__165_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__166_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__165_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(249, 73, 244, 219, 52, 137, 90, 232)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__166 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__166_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__167_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__166_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(177, 65, 208, 73, 5, 188, 46, 236)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__167 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__167_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__168_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__167_value),((lean_object*)(((size_t)(65) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(220, 183, 97, 37, 164, 15, 194, 67)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__168 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__168_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__169_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__168_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__169 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__169_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__170_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__169_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__170 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__170_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__171_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "lam"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__171 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__171_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__171_value),LEAN_SCALAR_PTR_LITERAL(127, 151, 111, 115, 93, 99, 227, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__174_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__171_value),LEAN_SCALAR_PTR_LITERAL(127, 151, 111, 115, 93, 99, 227, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__174 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__174_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__175_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__174_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(10, 161, 49, 40, 160, 77, 154, 177)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__175 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__175_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__176_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__175_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(53, 97, 232, 116, 49, 255, 228, 181)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__176 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__176_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__177_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__176_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(102, 67, 207, 155, 208, 111, 35, 80)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__177 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__177_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__178_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__177_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(153, 58, 44, 109, 234, 212, 71, 250)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__178 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__178_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__179_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__178_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(249, 7, 206, 83, 231, 98, 69, 3)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__179 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__179_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__180_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__179_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(108, 105, 226, 168, 7, 249, 11, 208)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__180 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__180_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__181_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__180_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(132, 183, 165, 240, 125, 13, 132, 245)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__181 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__181_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__182_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__181_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(171, 200, 36, 153, 106, 244, 5, 91)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__182 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__182_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__183_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__182_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(107, 40, 28, 70, 95, 110, 242, 80)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__183 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__183_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__184_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__183_value),((lean_object*)(((size_t)(66) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(90, 189, 60, 155, 24, 108, 158, 191)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__184 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__184_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__185_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__184_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__185 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__185_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__186_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__185_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__186 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__186_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__187_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Ws"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__187 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__187_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__189_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__187_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__189 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__189_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__190_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__187_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__190 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__190_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__191_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__190_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(42, 162, 67, 86, 101, 208, 39, 109)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__191 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__191_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__192_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__191_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(149, 195, 174, 153, 170, 178, 181, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__192 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__192_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__193_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__192_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(134, 74, 193, 79, 195, 154, 222, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__193 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__193_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__194_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__193_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(57, 235, 180, 214, 153, 169, 167, 16)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__194 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__194_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__195_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__194_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(25, 75, 59, 178, 222, 186, 104, 205)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__195 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__195_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__196_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__195_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__10_value),LEAN_SCALAR_PTR_LITERAL(140, 141, 95, 251, 154, 189, 79, 109)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__196 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__196_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__197_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__196_value),((lean_object*)(((size_t)(568062471) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(36, 222, 220, 197, 66, 48, 151, 22)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__197 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__197_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__198_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__197_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(139, 131, 230, 42, 82, 51, 45, 104)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__198 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__198_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__199_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__198_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(203, 162, 0, 253, 221, 191, 128, 226)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__199 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__199_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__200_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__199_value),((lean_object*)(((size_t)(69) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(89, 24, 134, 255, 213, 41, 47, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__200 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__200_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__201_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__200_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__201 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__201_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__202_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__201_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__202 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__202_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termMO"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__0_value),LEAN_SCALAR_PTR_LITERAL(91, 33, 63, 160, 179, 188, 250, 228)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "MO"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "muMo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(241, 208, 7, 8, 65, 170, 18, 252)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(0, 101, 24, 148, 149, 100, 205, 106)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(14, 213, 114, 167, 76, 25, 32, 121)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muMo__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muMo__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termXX__"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__0_value),LEAN_SCALAR_PTR_LITERAL(189, 191, 181, 27, 249, 41, 199, 115)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "andthen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__2_value),LEAN_SCALAR_PTR_LITERAL(40, 255, 78, 30, 143, 119, 117, 174)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "XX "};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__4_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__6_value),LEAN_SCALAR_PTR_LITERAL(187, 230, 181, 162, 253, 146, 122, 119)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 7}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__7_value),((lean_object*)(((size_t)(1024) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__9_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__1_value),((lean_object*)(((size_t)(1022) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__10_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__11_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX____ = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "h1M"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(25, 84, 204, 217, 64, 117, 129, 115)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(0, 101, 24, 148, 149, 100, 205, 106)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(230, 169, 249, 222, 98, 111, 184, 122)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__4_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__6_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__7_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termDD__"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__0_value),LEAN_SCALAR_PTR_LITERAL(248, 192, 97, 65, 84, 157, 19, 173)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "DD "};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__4_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__1_value),((lean_object*)(((size_t)(1022) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__5_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__6_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD____ = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__6_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "d2M"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(250, 63, 220, 55, 126, 140, 59, 29)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(0, 101, 24, 148, 149, 100, 205, 106)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(221, 166, 231, 147, 167, 162, 130, 255)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__d2M__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__d2M__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termCC"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__0_value),LEAN_SCALAR_PTR_LITERAL(212, 32, 66, 40, 207, 183, 219, 150)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "CC"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "core"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(68, 80, 239, 126, 185, 130, 113, 107)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(0, 101, 24, 148, 149, 100, 205, 106)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(59, 227, 99, 112, 71, 108, 194, 215)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__core__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__core__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termST"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__0_value),LEAN_SCALAR_PTR_LITERAL(147, 245, 165, 184, 172, 79, 63, 98)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ST"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "muState"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(179, 81, 112, 189, 154, 8, 203, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__15_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(0, 101, 24, 148, 149, 100, 205, 106)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(204, 49, 226, 246, 51, 49, 224, 170)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muState__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muState__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__6(void){
_start:
{
lean_object* v___x_63_; lean_object* v___x_64_; 
v___x_63_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__5));
v___x_64_ = l_String_toRawSubstring_x27(v___x_63_);
return v___x_64_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14(void){
_start:
{
lean_object* v___x_83_; lean_object* v___x_84_; 
v___x_83_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__13));
v___x_84_ = l_String_toRawSubstring_x27(v___x_83_);
return v___x_84_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33(void){
_start:
{
lean_object* v___x_130_; lean_object* v___x_131_; 
v___x_130_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__32));
v___x_131_ = l_String_toRawSubstring_x27(v___x_130_);
return v___x_131_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49(void){
_start:
{
lean_object* v___x_174_; lean_object* v___x_175_; 
v___x_174_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__48));
v___x_175_ = l_String_toRawSubstring_x27(v___x_174_);
return v___x_175_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72(void){
_start:
{
lean_object* v___x_234_; lean_object* v___x_235_; 
v___x_234_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__71));
v___x_235_ = l_String_toRawSubstring_x27(v___x_234_);
return v___x_235_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85(void){
_start:
{
lean_object* v___x_263_; lean_object* v___x_264_; 
v___x_263_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__84));
v___x_264_ = l_String_toRawSubstring_x27(v___x_263_);
return v___x_264_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91(void){
_start:
{
lean_object* v___x_280_; lean_object* v___x_281_; 
v___x_280_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__90));
v___x_281_ = l_String_toRawSubstring_x27(v___x_280_);
return v___x_281_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108(void){
_start:
{
lean_object* v___x_325_; lean_object* v___x_326_; 
v___x_325_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__107));
v___x_326_ = l_String_toRawSubstring_x27(v___x_325_);
return v___x_326_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124(void){
_start:
{
lean_object* v___x_369_; lean_object* v___x_370_; 
v___x_369_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__123));
v___x_370_ = l_String_toRawSubstring_x27(v___x_369_);
return v___x_370_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140(void){
_start:
{
lean_object* v___x_413_; lean_object* v___x_414_; 
v___x_413_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__139));
v___x_414_ = l_String_toRawSubstring_x27(v___x_413_);
return v___x_414_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156(void){
_start:
{
lean_object* v___x_457_; lean_object* v___x_458_; 
v___x_457_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__155));
v___x_458_ = l_String_toRawSubstring_x27(v___x_457_);
return v___x_458_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172(void){
_start:
{
lean_object* v___x_501_; lean_object* v___x_502_; 
v___x_501_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__171));
v___x_502_ = l_String_toRawSubstring_x27(v___x_501_);
return v___x_502_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188(void){
_start:
{
lean_object* v___x_545_; lean_object* v___x_546_; 
v___x_545_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__187));
v___x_546_ = l_String_toRawSubstring_x27(v___x_545_);
return v___x_546_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1(lean_object* v_x_588_, lean_object* v_a_589_, lean_object* v_a_590_){
_start:
{
lean_object* v___x_591_; lean_object* v___x_592_; uint8_t v___x_593_; 
v___x_591_ = lean_box(0);
v___x_592_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__19));
v___x_593_ = l_Lean_Syntax_isOfKind(v_x_588_, v___x_592_);
if (v___x_593_ == 0)
{
lean_object* v___x_594_; lean_object* v___x_595_; 
v___x_594_ = lean_box(1);
v___x_595_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_595_, 0, v___x_594_);
lean_ctor_set(v___x_595_, 1, v_a_590_);
return v___x_595_;
}
else
{
lean_object* v_quotContext_596_; lean_object* v_currMacroScope_597_; lean_object* v_ref_598_; uint8_t v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; lean_object* v___x_624_; lean_object* v___x_625_; lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; lean_object* v___x_656_; lean_object* v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v___x_661_; lean_object* v___x_662_; lean_object* v___x_663_; lean_object* v___x_664_; lean_object* v___x_665_; lean_object* v___x_666_; lean_object* v___x_667_; lean_object* v___x_668_; lean_object* v___x_669_; lean_object* v___x_670_; lean_object* v___x_671_; lean_object* v___x_672_; lean_object* v___x_673_; lean_object* v___x_674_; lean_object* v___x_675_; lean_object* v___x_676_; lean_object* v___x_677_; lean_object* v___x_678_; lean_object* v___x_679_; lean_object* v___x_680_; lean_object* v___x_681_; lean_object* v___x_682_; lean_object* v___x_683_; lean_object* v___x_684_; lean_object* v___x_685_; lean_object* v___x_686_; lean_object* v___x_687_; lean_object* v___x_688_; lean_object* v___x_689_; lean_object* v___x_690_; lean_object* v___x_691_; lean_object* v___x_692_; lean_object* v___x_693_; 
v_quotContext_596_ = lean_ctor_get(v_a_589_, 1);
v_currMacroScope_597_ = lean_ctor_get(v_a_589_, 2);
v_ref_598_ = lean_ctor_get(v_a_589_, 5);
v___x_599_ = 0;
v___x_600_ = l_Lean_SourceInfo_fromRef(v_ref_598_, v___x_599_);
v___x_601_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
v___x_602_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__6);
v___x_603_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__7));
lean_inc_n(v_currMacroScope_597_, 13);
lean_inc_n(v_quotContext_596_, 13);
v___x_604_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_603_, v_currMacroScope_597_);
v___x_605_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__10));
lean_inc_n(v___x_600_, 21);
v___x_606_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_606_, 0, v___x_600_);
lean_ctor_set(v___x_606_, 1, v___x_602_);
lean_ctor_set(v___x_606_, 2, v___x_604_);
lean_ctor_set(v___x_606_, 3, v___x_605_);
v___x_607_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__12));
v___x_608_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14);
v___x_609_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_610_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_609_, v_currMacroScope_597_);
v___x_611_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__31));
v___x_612_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_612_, 0, v___x_600_);
lean_ctor_set(v___x_612_, 1, v___x_608_);
lean_ctor_set(v___x_612_, 2, v___x_610_);
lean_ctor_set(v___x_612_, 3, v___x_611_);
v___x_613_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33);
v___x_614_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_615_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_614_, v_currMacroScope_597_);
v___x_616_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__47));
v___x_617_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_617_, 0, v___x_600_);
lean_ctor_set(v___x_617_, 1, v___x_613_);
lean_ctor_set(v___x_617_, 2, v___x_615_);
lean_ctor_set(v___x_617_, 3, v___x_616_);
v___x_618_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49);
v___x_619_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_620_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_619_, v_currMacroScope_597_);
v___x_621_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__63));
v___x_622_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_622_, 0, v___x_600_);
lean_ctor_set(v___x_622_, 1, v___x_618_);
lean_ctor_set(v___x_622_, 2, v___x_620_);
lean_ctor_set(v___x_622_, 3, v___x_621_);
v___x_623_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65));
v___x_624_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67));
v___x_625_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__68));
v___x_626_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_626_, 0, v___x_600_);
lean_ctor_set(v___x_626_, 1, v___x_625_);
v___x_627_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__70));
v___x_628_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72);
v___x_629_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_591_, v_currMacroScope_597_);
v___x_630_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__83));
v___x_631_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_631_, 0, v___x_600_);
lean_ctor_set(v___x_631_, 1, v___x_628_);
lean_ctor_set(v___x_631_, 2, v___x_629_);
lean_ctor_set(v___x_631_, 3, v___x_630_);
v___x_632_ = l_Lean_Syntax_node1(v___x_600_, v___x_627_, v___x_631_);
v___x_633_ = l_Lean_Syntax_node2(v___x_600_, v___x_624_, v___x_626_, v___x_632_);
v___x_634_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85);
v___x_635_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86));
v___x_636_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_635_, v_currMacroScope_597_);
v___x_637_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__89));
v___x_638_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_638_, 0, v___x_600_);
lean_ctor_set(v___x_638_, 1, v___x_634_);
lean_ctor_set(v___x_638_, 2, v___x_636_);
lean_ctor_set(v___x_638_, 3, v___x_637_);
v___x_639_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91);
v___x_640_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_641_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_640_, v_currMacroScope_597_);
v___x_642_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__105));
v___x_643_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_643_, 0, v___x_600_);
lean_ctor_set(v___x_643_, 1, v___x_639_);
lean_ctor_set(v___x_643_, 2, v___x_641_);
lean_ctor_set(v___x_643_, 3, v___x_642_);
v___x_644_ = l_Lean_Syntax_node1(v___x_600_, v___x_607_, v___x_643_);
v___x_645_ = l_Lean_Syntax_node2(v___x_600_, v___x_601_, v___x_638_, v___x_644_);
v___x_646_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__106));
v___x_647_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_647_, 0, v___x_600_);
lean_ctor_set(v___x_647_, 1, v___x_646_);
v___x_648_ = l_Lean_Syntax_node3(v___x_600_, v___x_623_, v___x_633_, v___x_645_, v___x_647_);
v___x_649_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108);
v___x_650_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109));
v___x_651_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_650_, v_currMacroScope_597_);
v___x_652_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__122));
v___x_653_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_653_, 0, v___x_600_);
lean_ctor_set(v___x_653_, 1, v___x_649_);
lean_ctor_set(v___x_653_, 2, v___x_651_);
lean_ctor_set(v___x_653_, 3, v___x_652_);
v___x_654_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124);
v___x_655_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125));
v___x_656_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_655_, v_currMacroScope_597_);
v___x_657_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__138));
v___x_658_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_658_, 0, v___x_600_);
lean_ctor_set(v___x_658_, 1, v___x_654_);
lean_ctor_set(v___x_658_, 2, v___x_656_);
lean_ctor_set(v___x_658_, 3, v___x_657_);
v___x_659_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140);
v___x_660_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141));
v___x_661_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_660_, v_currMacroScope_597_);
v___x_662_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__154));
v___x_663_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_663_, 0, v___x_600_);
lean_ctor_set(v___x_663_, 1, v___x_659_);
lean_ctor_set(v___x_663_, 2, v___x_661_);
lean_ctor_set(v___x_663_, 3, v___x_662_);
v___x_664_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156);
v___x_665_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157));
v___x_666_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_665_, v_currMacroScope_597_);
v___x_667_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__170));
v___x_668_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_668_, 0, v___x_600_);
lean_ctor_set(v___x_668_, 1, v___x_664_);
lean_ctor_set(v___x_668_, 2, v___x_666_);
lean_ctor_set(v___x_668_, 3, v___x_667_);
v___x_669_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172);
v___x_670_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173));
v___x_671_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_670_, v_currMacroScope_597_);
v___x_672_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__186));
v___x_673_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_673_, 0, v___x_600_);
lean_ctor_set(v___x_673_, 1, v___x_669_);
lean_ctor_set(v___x_673_, 2, v___x_671_);
lean_ctor_set(v___x_673_, 3, v___x_672_);
v___x_674_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188);
v___x_675_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__189));
v___x_676_ = l_Lean_addMacroScope(v_quotContext_596_, v___x_675_, v_currMacroScope_597_);
v___x_677_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__202));
v___x_678_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_678_, 0, v___x_600_);
lean_ctor_set(v___x_678_, 1, v___x_674_);
lean_ctor_set(v___x_678_, 2, v___x_676_);
lean_ctor_set(v___x_678_, 3, v___x_677_);
v___x_679_ = lean_unsigned_to_nat(10u);
v___x_680_ = lean_mk_empty_array_with_capacity(v___x_679_);
v___x_681_ = lean_array_push(v___x_680_, v___x_612_);
v___x_682_ = lean_array_push(v___x_681_, v___x_617_);
v___x_683_ = lean_array_push(v___x_682_, v___x_622_);
v___x_684_ = lean_array_push(v___x_683_, v___x_648_);
v___x_685_ = lean_array_push(v___x_684_, v___x_653_);
v___x_686_ = lean_array_push(v___x_685_, v___x_658_);
v___x_687_ = lean_array_push(v___x_686_, v___x_663_);
v___x_688_ = lean_array_push(v___x_687_, v___x_668_);
v___x_689_ = lean_array_push(v___x_688_, v___x_673_);
v___x_690_ = lean_array_push(v___x_689_, v___x_678_);
v___x_691_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_691_, 0, v___x_600_);
lean_ctor_set(v___x_691_, 1, v___x_607_);
lean_ctor_set(v___x_691_, 2, v___x_690_);
v___x_692_ = l_Lean_Syntax_node2(v___x_600_, v___x_601_, v___x_606_, v___x_691_);
v___x_693_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_693_, 0, v___x_692_);
lean_ctor_set(v___x_693_, 1, v_a_590_);
return v___x_693_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___boxed(lean_object* v_x_694_, lean_object* v_a_695_, lean_object* v_a_696_){
_start:
{
lean_object* v_res_697_; 
v_res_697_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1(v_x_694_, v_a_695_, v_a_696_);
lean_dec_ref(v_a_695_);
return v_res_697_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1(lean_object* v_x_701_, lean_object* v_a_702_, lean_object* v_a_703_){
_start:
{
lean_object* v___x_704_; uint8_t v___x_705_; 
v___x_704_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
lean_inc(v_x_701_);
v___x_705_ = l_Lean_Syntax_isOfKind(v_x_701_, v___x_704_);
if (v___x_705_ == 0)
{
lean_object* v___x_706_; lean_object* v___x_707_; 
lean_dec(v_x_701_);
v___x_706_ = lean_box(0);
v___x_707_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_707_, 0, v___x_706_);
lean_ctor_set(v___x_707_, 1, v_a_703_);
return v___x_707_;
}
else
{
lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; uint8_t v___x_711_; 
v___x_708_ = lean_unsigned_to_nat(0u);
v___x_709_ = l_Lean_Syntax_getArg(v_x_701_, v___x_708_);
v___x_710_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__1));
lean_inc(v___x_709_);
v___x_711_ = l_Lean_Syntax_isOfKind(v___x_709_, v___x_710_);
if (v___x_711_ == 0)
{
lean_object* v___x_712_; lean_object* v___x_713_; 
lean_dec(v___x_709_);
lean_dec(v_x_701_);
v___x_712_ = lean_box(0);
v___x_713_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_713_, 0, v___x_712_);
lean_ctor_set(v___x_713_, 1, v_a_703_);
return v___x_713_;
}
else
{
lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; uint8_t v___x_717_; 
v___x_714_ = lean_unsigned_to_nat(1u);
v___x_715_ = l_Lean_Syntax_getArg(v_x_701_, v___x_714_);
lean_dec(v_x_701_);
v___x_716_ = lean_unsigned_to_nat(10u);
lean_inc(v___x_715_);
v___x_717_ = l_Lean_Syntax_matchesNull(v___x_715_, v___x_716_);
if (v___x_717_ == 0)
{
lean_object* v___x_718_; lean_object* v___x_719_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_718_ = lean_box(0);
v___x_719_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_719_, 0, v___x_718_);
lean_ctor_set(v___x_719_, 1, v_a_703_);
return v___x_719_;
}
else
{
lean_object* v___x_720_; lean_object* v___x_721_; uint8_t v___x_722_; 
v___x_720_ = l_Lean_Syntax_getArg(v___x_715_, v___x_708_);
v___x_721_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_722_ = l_Lean_Syntax_matchesIdent(v___x_720_, v___x_721_);
lean_dec(v___x_720_);
if (v___x_722_ == 0)
{
lean_object* v___x_723_; lean_object* v___x_724_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_723_ = lean_box(0);
v___x_724_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_724_, 0, v___x_723_);
lean_ctor_set(v___x_724_, 1, v_a_703_);
return v___x_724_;
}
else
{
lean_object* v___x_725_; lean_object* v___x_726_; uint8_t v___x_727_; 
v___x_725_ = l_Lean_Syntax_getArg(v___x_715_, v___x_714_);
v___x_726_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_727_ = l_Lean_Syntax_matchesIdent(v___x_725_, v___x_726_);
lean_dec(v___x_725_);
if (v___x_727_ == 0)
{
lean_object* v___x_728_; lean_object* v___x_729_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_728_ = lean_box(0);
v___x_729_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_729_, 0, v___x_728_);
lean_ctor_set(v___x_729_, 1, v_a_703_);
return v___x_729_;
}
else
{
lean_object* v___x_730_; lean_object* v___x_731_; lean_object* v___x_732_; uint8_t v___x_733_; 
v___x_730_ = lean_unsigned_to_nat(2u);
v___x_731_ = l_Lean_Syntax_getArg(v___x_715_, v___x_730_);
v___x_732_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_733_ = l_Lean_Syntax_matchesIdent(v___x_731_, v___x_732_);
lean_dec(v___x_731_);
if (v___x_733_ == 0)
{
lean_object* v___x_734_; lean_object* v___x_735_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_734_ = lean_box(0);
v___x_735_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_735_, 0, v___x_734_);
lean_ctor_set(v___x_735_, 1, v_a_703_);
return v___x_735_;
}
else
{
lean_object* v___x_736_; lean_object* v___x_737_; uint8_t v___x_738_; 
v___x_736_ = lean_unsigned_to_nat(3u);
v___x_737_ = l_Lean_Syntax_getArg(v___x_715_, v___x_736_);
lean_inc(v___x_737_);
v___x_738_ = l_Lean_Syntax_isOfKind(v___x_737_, v___x_704_);
if (v___x_738_ == 0)
{
lean_object* v___x_739_; lean_object* v___x_740_; 
lean_dec(v___x_737_);
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_739_ = lean_box(0);
v___x_740_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_740_, 0, v___x_739_);
lean_ctor_set(v___x_740_, 1, v_a_703_);
return v___x_740_;
}
else
{
lean_object* v___x_741_; lean_object* v___x_742_; uint8_t v___x_743_; 
v___x_741_ = l_Lean_Syntax_getArg(v___x_737_, v___x_708_);
v___x_742_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86));
v___x_743_ = l_Lean_Syntax_matchesIdent(v___x_741_, v___x_742_);
lean_dec(v___x_741_);
if (v___x_743_ == 0)
{
lean_object* v___x_744_; lean_object* v___x_745_; 
lean_dec(v___x_737_);
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_744_ = lean_box(0);
v___x_745_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_745_, 0, v___x_744_);
lean_ctor_set(v___x_745_, 1, v_a_703_);
return v___x_745_;
}
else
{
lean_object* v___x_746_; uint8_t v___x_747_; 
v___x_746_ = l_Lean_Syntax_getArg(v___x_737_, v___x_714_);
lean_dec(v___x_737_);
lean_inc(v___x_746_);
v___x_747_ = l_Lean_Syntax_matchesNull(v___x_746_, v___x_714_);
if (v___x_747_ == 0)
{
lean_object* v___x_748_; lean_object* v___x_749_; 
lean_dec(v___x_746_);
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_748_ = lean_box(0);
v___x_749_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_749_, 0, v___x_748_);
lean_ctor_set(v___x_749_, 1, v_a_703_);
return v___x_749_;
}
else
{
lean_object* v___x_750_; lean_object* v___x_751_; uint8_t v___x_752_; 
v___x_750_ = l_Lean_Syntax_getArg(v___x_746_, v___x_708_);
lean_dec(v___x_746_);
v___x_751_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_752_ = l_Lean_Syntax_matchesIdent(v___x_750_, v___x_751_);
lean_dec(v___x_750_);
if (v___x_752_ == 0)
{
lean_object* v___x_753_; lean_object* v___x_754_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_753_ = lean_box(0);
v___x_754_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_754_, 0, v___x_753_);
lean_ctor_set(v___x_754_, 1, v_a_703_);
return v___x_754_;
}
else
{
lean_object* v___x_755_; lean_object* v___x_756_; lean_object* v___x_757_; uint8_t v___x_758_; 
v___x_755_ = lean_unsigned_to_nat(4u);
v___x_756_ = l_Lean_Syntax_getArg(v___x_715_, v___x_755_);
v___x_757_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109));
v___x_758_ = l_Lean_Syntax_matchesIdent(v___x_756_, v___x_757_);
lean_dec(v___x_756_);
if (v___x_758_ == 0)
{
lean_object* v___x_759_; lean_object* v___x_760_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_759_ = lean_box(0);
v___x_760_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_760_, 0, v___x_759_);
lean_ctor_set(v___x_760_, 1, v_a_703_);
return v___x_760_;
}
else
{
lean_object* v___x_761_; lean_object* v___x_762_; lean_object* v___x_763_; uint8_t v___x_764_; 
v___x_761_ = lean_unsigned_to_nat(5u);
v___x_762_ = l_Lean_Syntax_getArg(v___x_715_, v___x_761_);
v___x_763_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125));
v___x_764_ = l_Lean_Syntax_matchesIdent(v___x_762_, v___x_763_);
lean_dec(v___x_762_);
if (v___x_764_ == 0)
{
lean_object* v___x_765_; lean_object* v___x_766_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_765_ = lean_box(0);
v___x_766_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_766_, 0, v___x_765_);
lean_ctor_set(v___x_766_, 1, v_a_703_);
return v___x_766_;
}
else
{
lean_object* v___x_767_; lean_object* v___x_768_; lean_object* v___x_769_; uint8_t v___x_770_; 
v___x_767_ = lean_unsigned_to_nat(6u);
v___x_768_ = l_Lean_Syntax_getArg(v___x_715_, v___x_767_);
v___x_769_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141));
v___x_770_ = l_Lean_Syntax_matchesIdent(v___x_768_, v___x_769_);
lean_dec(v___x_768_);
if (v___x_770_ == 0)
{
lean_object* v___x_771_; lean_object* v___x_772_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_771_ = lean_box(0);
v___x_772_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_772_, 0, v___x_771_);
lean_ctor_set(v___x_772_, 1, v_a_703_);
return v___x_772_;
}
else
{
lean_object* v___x_773_; lean_object* v___x_774_; lean_object* v___x_775_; uint8_t v___x_776_; 
v___x_773_ = lean_unsigned_to_nat(7u);
v___x_774_ = l_Lean_Syntax_getArg(v___x_715_, v___x_773_);
v___x_775_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157));
v___x_776_ = l_Lean_Syntax_matchesIdent(v___x_774_, v___x_775_);
lean_dec(v___x_774_);
if (v___x_776_ == 0)
{
lean_object* v___x_777_; lean_object* v___x_778_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_777_ = lean_box(0);
v___x_778_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_778_, 0, v___x_777_);
lean_ctor_set(v___x_778_, 1, v_a_703_);
return v___x_778_;
}
else
{
lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; uint8_t v___x_782_; 
v___x_779_ = lean_unsigned_to_nat(8u);
v___x_780_ = l_Lean_Syntax_getArg(v___x_715_, v___x_779_);
v___x_781_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173));
v___x_782_ = l_Lean_Syntax_matchesIdent(v___x_780_, v___x_781_);
lean_dec(v___x_780_);
if (v___x_782_ == 0)
{
lean_object* v___x_783_; lean_object* v___x_784_; 
lean_dec(v___x_715_);
lean_dec(v___x_709_);
v___x_783_ = lean_box(0);
v___x_784_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_784_, 0, v___x_783_);
lean_ctor_set(v___x_784_, 1, v_a_703_);
return v___x_784_;
}
else
{
lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_787_; uint8_t v___x_788_; 
v___x_785_ = lean_unsigned_to_nat(9u);
v___x_786_ = l_Lean_Syntax_getArg(v___x_715_, v___x_785_);
lean_dec(v___x_715_);
v___x_787_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__189));
v___x_788_ = l_Lean_Syntax_matchesIdent(v___x_786_, v___x_787_);
lean_dec(v___x_786_);
if (v___x_788_ == 0)
{
lean_object* v___x_789_; lean_object* v___x_790_; 
lean_dec(v___x_709_);
v___x_789_ = lean_box(0);
v___x_790_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_790_, 0, v___x_789_);
lean_ctor_set(v___x_790_, 1, v_a_703_);
return v___x_790_;
}
else
{
lean_object* v_ref_791_; uint8_t v___x_792_; lean_object* v___x_793_; lean_object* v___x_794_; lean_object* v___x_795_; lean_object* v___x_796_; lean_object* v___x_797_; lean_object* v___x_798_; 
v_ref_791_ = l_Lean_replaceRef(v___x_709_, v_a_702_);
lean_dec(v___x_709_);
v___x_792_ = 0;
v___x_793_ = l_Lean_SourceInfo_fromRef(v_ref_791_, v___x_792_);
lean_dec(v_ref_791_);
v___x_794_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__19));
v___x_795_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__20));
lean_inc(v___x_793_);
v___x_796_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_796_, 0, v___x_793_);
lean_ctor_set(v___x_796_, 1, v___x_795_);
v___x_797_ = l_Lean_Syntax_node1(v___x_793_, v___x_794_, v___x_796_);
v___x_798_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_798_, 0, v___x_797_);
lean_ctor_set(v___x_798_, 1, v_a_703_);
return v___x_798_;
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
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___boxed(lean_object* v_x_799_, lean_object* v_a_800_, lean_object* v_a_801_){
_start:
{
lean_object* v_res_802_; 
v_res_802_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1(v_x_799_, v_a_800_, v_a_801_);
lean_dec(v_a_800_);
return v_res_802_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__1(void){
_start:
{
lean_object* v___x_816_; lean_object* v___x_817_; 
v___x_816_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__0));
v___x_817_ = l_String_toRawSubstring_x27(v___x_816_);
return v___x_817_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1(lean_object* v_x_832_, lean_object* v_a_833_, lean_object* v_a_834_){
_start:
{
lean_object* v___x_835_; lean_object* v___x_836_; uint8_t v___x_837_; 
v___x_835_ = lean_box(0);
v___x_836_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1));
v___x_837_ = l_Lean_Syntax_isOfKind(v_x_832_, v___x_836_);
if (v___x_837_ == 0)
{
lean_object* v___x_838_; lean_object* v___x_839_; 
v___x_838_ = lean_box(1);
v___x_839_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_839_, 0, v___x_838_);
lean_ctor_set(v___x_839_, 1, v_a_834_);
return v___x_839_;
}
else
{
lean_object* v_quotContext_840_; lean_object* v_currMacroScope_841_; lean_object* v_ref_842_; uint8_t v___x_843_; lean_object* v___x_844_; lean_object* v___x_845_; lean_object* v___x_846_; lean_object* v___x_847_; lean_object* v___x_848_; lean_object* v___x_849_; lean_object* v___x_850_; lean_object* v___x_851_; lean_object* v___x_852_; lean_object* v___x_853_; lean_object* v___x_854_; lean_object* v___x_855_; lean_object* v___x_856_; lean_object* v___x_857_; lean_object* v___x_858_; lean_object* v___x_859_; lean_object* v___x_860_; lean_object* v___x_861_; lean_object* v___x_862_; lean_object* v___x_863_; lean_object* v___x_864_; lean_object* v___x_865_; lean_object* v___x_866_; lean_object* v___x_867_; lean_object* v___x_868_; lean_object* v___x_869_; lean_object* v___x_870_; lean_object* v___x_871_; lean_object* v___x_872_; lean_object* v___x_873_; lean_object* v___x_874_; lean_object* v___x_875_; lean_object* v___x_876_; lean_object* v___x_877_; lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; lean_object* v___x_883_; lean_object* v___x_884_; lean_object* v___x_885_; lean_object* v___x_886_; lean_object* v___x_887_; lean_object* v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; lean_object* v___x_891_; lean_object* v___x_892_; lean_object* v___x_893_; lean_object* v___x_894_; lean_object* v___x_895_; lean_object* v___x_896_; lean_object* v___x_897_; lean_object* v___x_898_; lean_object* v___x_899_; lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; lean_object* v___x_904_; lean_object* v___x_905_; lean_object* v___x_906_; lean_object* v___x_907_; lean_object* v___x_908_; lean_object* v___x_909_; lean_object* v___x_910_; lean_object* v___x_911_; lean_object* v___x_912_; lean_object* v___x_913_; lean_object* v___x_914_; lean_object* v___x_915_; lean_object* v___x_916_; lean_object* v___x_917_; lean_object* v___x_918_; lean_object* v___x_919_; lean_object* v___x_920_; lean_object* v___x_921_; lean_object* v___x_922_; lean_object* v___x_923_; lean_object* v___x_924_; lean_object* v___x_925_; lean_object* v___x_926_; lean_object* v___x_927_; lean_object* v___x_928_; lean_object* v___x_929_; lean_object* v___x_930_; lean_object* v___x_931_; lean_object* v___x_932_; lean_object* v___x_933_; lean_object* v___x_934_; lean_object* v___x_935_; lean_object* v___x_936_; lean_object* v___x_937_; 
v_quotContext_840_ = lean_ctor_get(v_a_833_, 1);
v_currMacroScope_841_ = lean_ctor_get(v_a_833_, 2);
v_ref_842_ = lean_ctor_get(v_a_833_, 5);
v___x_843_ = 0;
v___x_844_ = l_Lean_SourceInfo_fromRef(v_ref_842_, v___x_843_);
v___x_845_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
v___x_846_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__1);
v___x_847_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__2));
lean_inc_n(v_currMacroScope_841_, 13);
lean_inc_n(v_quotContext_840_, 13);
v___x_848_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_847_, v_currMacroScope_841_);
v___x_849_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___closed__5));
lean_inc_n(v___x_844_, 21);
v___x_850_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_850_, 0, v___x_844_);
lean_ctor_set(v___x_850_, 1, v___x_846_);
lean_ctor_set(v___x_850_, 2, v___x_848_);
lean_ctor_set(v___x_850_, 3, v___x_849_);
v___x_851_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__12));
v___x_852_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14);
v___x_853_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_854_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_853_, v_currMacroScope_841_);
v___x_855_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__31));
v___x_856_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_856_, 0, v___x_844_);
lean_ctor_set(v___x_856_, 1, v___x_852_);
lean_ctor_set(v___x_856_, 2, v___x_854_);
lean_ctor_set(v___x_856_, 3, v___x_855_);
v___x_857_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33);
v___x_858_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_859_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_858_, v_currMacroScope_841_);
v___x_860_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__47));
v___x_861_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_861_, 0, v___x_844_);
lean_ctor_set(v___x_861_, 1, v___x_857_);
lean_ctor_set(v___x_861_, 2, v___x_859_);
lean_ctor_set(v___x_861_, 3, v___x_860_);
v___x_862_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49);
v___x_863_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_864_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_863_, v_currMacroScope_841_);
v___x_865_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__63));
v___x_866_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_866_, 0, v___x_844_);
lean_ctor_set(v___x_866_, 1, v___x_862_);
lean_ctor_set(v___x_866_, 2, v___x_864_);
lean_ctor_set(v___x_866_, 3, v___x_865_);
v___x_867_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65));
v___x_868_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67));
v___x_869_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__68));
v___x_870_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_870_, 0, v___x_844_);
lean_ctor_set(v___x_870_, 1, v___x_869_);
v___x_871_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__70));
v___x_872_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72);
v___x_873_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_835_, v_currMacroScope_841_);
v___x_874_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__83));
v___x_875_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_875_, 0, v___x_844_);
lean_ctor_set(v___x_875_, 1, v___x_872_);
lean_ctor_set(v___x_875_, 2, v___x_873_);
lean_ctor_set(v___x_875_, 3, v___x_874_);
v___x_876_ = l_Lean_Syntax_node1(v___x_844_, v___x_871_, v___x_875_);
v___x_877_ = l_Lean_Syntax_node2(v___x_844_, v___x_868_, v___x_870_, v___x_876_);
v___x_878_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85);
v___x_879_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86));
v___x_880_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_879_, v_currMacroScope_841_);
v___x_881_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__89));
v___x_882_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_882_, 0, v___x_844_);
lean_ctor_set(v___x_882_, 1, v___x_878_);
lean_ctor_set(v___x_882_, 2, v___x_880_);
lean_ctor_set(v___x_882_, 3, v___x_881_);
v___x_883_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91);
v___x_884_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_885_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_884_, v_currMacroScope_841_);
v___x_886_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__105));
v___x_887_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_887_, 0, v___x_844_);
lean_ctor_set(v___x_887_, 1, v___x_883_);
lean_ctor_set(v___x_887_, 2, v___x_885_);
lean_ctor_set(v___x_887_, 3, v___x_886_);
v___x_888_ = l_Lean_Syntax_node1(v___x_844_, v___x_851_, v___x_887_);
v___x_889_ = l_Lean_Syntax_node2(v___x_844_, v___x_845_, v___x_882_, v___x_888_);
v___x_890_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__106));
v___x_891_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_891_, 0, v___x_844_);
lean_ctor_set(v___x_891_, 1, v___x_890_);
v___x_892_ = l_Lean_Syntax_node3(v___x_844_, v___x_867_, v___x_877_, v___x_889_, v___x_891_);
v___x_893_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108);
v___x_894_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109));
v___x_895_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_894_, v_currMacroScope_841_);
v___x_896_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__122));
v___x_897_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_897_, 0, v___x_844_);
lean_ctor_set(v___x_897_, 1, v___x_893_);
lean_ctor_set(v___x_897_, 2, v___x_895_);
lean_ctor_set(v___x_897_, 3, v___x_896_);
v___x_898_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124);
v___x_899_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125));
v___x_900_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_899_, v_currMacroScope_841_);
v___x_901_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__138));
v___x_902_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_902_, 0, v___x_844_);
lean_ctor_set(v___x_902_, 1, v___x_898_);
lean_ctor_set(v___x_902_, 2, v___x_900_);
lean_ctor_set(v___x_902_, 3, v___x_901_);
v___x_903_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140);
v___x_904_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141));
v___x_905_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_904_, v_currMacroScope_841_);
v___x_906_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__154));
v___x_907_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_907_, 0, v___x_844_);
lean_ctor_set(v___x_907_, 1, v___x_903_);
lean_ctor_set(v___x_907_, 2, v___x_905_);
lean_ctor_set(v___x_907_, 3, v___x_906_);
v___x_908_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156);
v___x_909_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157));
v___x_910_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_909_, v_currMacroScope_841_);
v___x_911_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__170));
v___x_912_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_912_, 0, v___x_844_);
lean_ctor_set(v___x_912_, 1, v___x_908_);
lean_ctor_set(v___x_912_, 2, v___x_910_);
lean_ctor_set(v___x_912_, 3, v___x_911_);
v___x_913_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172);
v___x_914_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173));
v___x_915_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_914_, v_currMacroScope_841_);
v___x_916_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__186));
v___x_917_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_917_, 0, v___x_844_);
lean_ctor_set(v___x_917_, 1, v___x_913_);
lean_ctor_set(v___x_917_, 2, v___x_915_);
lean_ctor_set(v___x_917_, 3, v___x_916_);
v___x_918_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188);
v___x_919_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__189));
v___x_920_ = l_Lean_addMacroScope(v_quotContext_840_, v___x_919_, v_currMacroScope_841_);
v___x_921_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__202));
v___x_922_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_922_, 0, v___x_844_);
lean_ctor_set(v___x_922_, 1, v___x_918_);
lean_ctor_set(v___x_922_, 2, v___x_920_);
lean_ctor_set(v___x_922_, 3, v___x_921_);
v___x_923_ = lean_unsigned_to_nat(10u);
v___x_924_ = lean_mk_empty_array_with_capacity(v___x_923_);
v___x_925_ = lean_array_push(v___x_924_, v___x_856_);
v___x_926_ = lean_array_push(v___x_925_, v___x_861_);
v___x_927_ = lean_array_push(v___x_926_, v___x_866_);
v___x_928_ = lean_array_push(v___x_927_, v___x_892_);
v___x_929_ = lean_array_push(v___x_928_, v___x_897_);
v___x_930_ = lean_array_push(v___x_929_, v___x_902_);
v___x_931_ = lean_array_push(v___x_930_, v___x_907_);
v___x_932_ = lean_array_push(v___x_931_, v___x_912_);
v___x_933_ = lean_array_push(v___x_932_, v___x_917_);
v___x_934_ = lean_array_push(v___x_933_, v___x_922_);
v___x_935_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_935_, 0, v___x_844_);
lean_ctor_set(v___x_935_, 1, v___x_851_);
lean_ctor_set(v___x_935_, 2, v___x_934_);
v___x_936_ = l_Lean_Syntax_node2(v___x_844_, v___x_845_, v___x_850_, v___x_935_);
v___x_937_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_937_, 0, v___x_936_);
lean_ctor_set(v___x_937_, 1, v_a_834_);
return v___x_937_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1___boxed(lean_object* v_x_938_, lean_object* v_a_939_, lean_object* v_a_940_){
_start:
{
lean_object* v_res_941_; 
v_res_941_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termMO__1(v_x_938_, v_a_939_, v_a_940_);
lean_dec_ref(v_a_939_);
return v_res_941_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muMo__1(lean_object* v_x_942_, lean_object* v_a_943_, lean_object* v_a_944_){
_start:
{
lean_object* v___x_945_; uint8_t v___x_946_; 
v___x_945_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
lean_inc(v_x_942_);
v___x_946_ = l_Lean_Syntax_isOfKind(v_x_942_, v___x_945_);
if (v___x_946_ == 0)
{
lean_object* v___x_947_; lean_object* v___x_948_; 
lean_dec(v_x_942_);
v___x_947_ = lean_box(0);
v___x_948_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_948_, 0, v___x_947_);
lean_ctor_set(v___x_948_, 1, v_a_944_);
return v___x_948_;
}
else
{
lean_object* v___x_949_; lean_object* v___x_950_; lean_object* v___x_951_; uint8_t v___x_952_; 
v___x_949_ = lean_unsigned_to_nat(0u);
v___x_950_ = l_Lean_Syntax_getArg(v_x_942_, v___x_949_);
v___x_951_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__1));
lean_inc(v___x_950_);
v___x_952_ = l_Lean_Syntax_isOfKind(v___x_950_, v___x_951_);
if (v___x_952_ == 0)
{
lean_object* v___x_953_; lean_object* v___x_954_; 
lean_dec(v___x_950_);
lean_dec(v_x_942_);
v___x_953_ = lean_box(0);
v___x_954_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_954_, 0, v___x_953_);
lean_ctor_set(v___x_954_, 1, v_a_944_);
return v___x_954_;
}
else
{
lean_object* v___x_955_; lean_object* v___x_956_; lean_object* v___x_957_; uint8_t v___x_958_; 
v___x_955_ = lean_unsigned_to_nat(1u);
v___x_956_ = l_Lean_Syntax_getArg(v_x_942_, v___x_955_);
lean_dec(v_x_942_);
v___x_957_ = lean_unsigned_to_nat(10u);
lean_inc(v___x_956_);
v___x_958_ = l_Lean_Syntax_matchesNull(v___x_956_, v___x_957_);
if (v___x_958_ == 0)
{
lean_object* v___x_959_; lean_object* v___x_960_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_959_ = lean_box(0);
v___x_960_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_960_, 0, v___x_959_);
lean_ctor_set(v___x_960_, 1, v_a_944_);
return v___x_960_;
}
else
{
lean_object* v___x_961_; lean_object* v___x_962_; uint8_t v___x_963_; 
v___x_961_ = l_Lean_Syntax_getArg(v___x_956_, v___x_949_);
v___x_962_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_963_ = l_Lean_Syntax_matchesIdent(v___x_961_, v___x_962_);
lean_dec(v___x_961_);
if (v___x_963_ == 0)
{
lean_object* v___x_964_; lean_object* v___x_965_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_964_ = lean_box(0);
v___x_965_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_965_, 0, v___x_964_);
lean_ctor_set(v___x_965_, 1, v_a_944_);
return v___x_965_;
}
else
{
lean_object* v___x_966_; lean_object* v___x_967_; uint8_t v___x_968_; 
v___x_966_ = l_Lean_Syntax_getArg(v___x_956_, v___x_955_);
v___x_967_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_968_ = l_Lean_Syntax_matchesIdent(v___x_966_, v___x_967_);
lean_dec(v___x_966_);
if (v___x_968_ == 0)
{
lean_object* v___x_969_; lean_object* v___x_970_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_969_ = lean_box(0);
v___x_970_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_970_, 0, v___x_969_);
lean_ctor_set(v___x_970_, 1, v_a_944_);
return v___x_970_;
}
else
{
lean_object* v___x_971_; lean_object* v___x_972_; lean_object* v___x_973_; uint8_t v___x_974_; 
v___x_971_ = lean_unsigned_to_nat(2u);
v___x_972_ = l_Lean_Syntax_getArg(v___x_956_, v___x_971_);
v___x_973_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_974_ = l_Lean_Syntax_matchesIdent(v___x_972_, v___x_973_);
lean_dec(v___x_972_);
if (v___x_974_ == 0)
{
lean_object* v___x_975_; lean_object* v___x_976_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_975_ = lean_box(0);
v___x_976_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_976_, 0, v___x_975_);
lean_ctor_set(v___x_976_, 1, v_a_944_);
return v___x_976_;
}
else
{
lean_object* v___x_977_; lean_object* v___x_978_; uint8_t v___x_979_; 
v___x_977_ = lean_unsigned_to_nat(3u);
v___x_978_ = l_Lean_Syntax_getArg(v___x_956_, v___x_977_);
lean_inc(v___x_978_);
v___x_979_ = l_Lean_Syntax_isOfKind(v___x_978_, v___x_945_);
if (v___x_979_ == 0)
{
lean_object* v___x_980_; lean_object* v___x_981_; 
lean_dec(v___x_978_);
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_980_ = lean_box(0);
v___x_981_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_981_, 0, v___x_980_);
lean_ctor_set(v___x_981_, 1, v_a_944_);
return v___x_981_;
}
else
{
lean_object* v___x_982_; lean_object* v___x_983_; uint8_t v___x_984_; 
v___x_982_ = l_Lean_Syntax_getArg(v___x_978_, v___x_949_);
v___x_983_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86));
v___x_984_ = l_Lean_Syntax_matchesIdent(v___x_982_, v___x_983_);
lean_dec(v___x_982_);
if (v___x_984_ == 0)
{
lean_object* v___x_985_; lean_object* v___x_986_; 
lean_dec(v___x_978_);
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_985_ = lean_box(0);
v___x_986_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_986_, 0, v___x_985_);
lean_ctor_set(v___x_986_, 1, v_a_944_);
return v___x_986_;
}
else
{
lean_object* v___x_987_; uint8_t v___x_988_; 
v___x_987_ = l_Lean_Syntax_getArg(v___x_978_, v___x_955_);
lean_dec(v___x_978_);
lean_inc(v___x_987_);
v___x_988_ = l_Lean_Syntax_matchesNull(v___x_987_, v___x_955_);
if (v___x_988_ == 0)
{
lean_object* v___x_989_; lean_object* v___x_990_; 
lean_dec(v___x_987_);
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_989_ = lean_box(0);
v___x_990_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_990_, 0, v___x_989_);
lean_ctor_set(v___x_990_, 1, v_a_944_);
return v___x_990_;
}
else
{
lean_object* v___x_991_; lean_object* v___x_992_; uint8_t v___x_993_; 
v___x_991_ = l_Lean_Syntax_getArg(v___x_987_, v___x_949_);
lean_dec(v___x_987_);
v___x_992_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_993_ = l_Lean_Syntax_matchesIdent(v___x_991_, v___x_992_);
lean_dec(v___x_991_);
if (v___x_993_ == 0)
{
lean_object* v___x_994_; lean_object* v___x_995_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_994_ = lean_box(0);
v___x_995_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_995_, 0, v___x_994_);
lean_ctor_set(v___x_995_, 1, v_a_944_);
return v___x_995_;
}
else
{
lean_object* v___x_996_; lean_object* v___x_997_; lean_object* v___x_998_; uint8_t v___x_999_; 
v___x_996_ = lean_unsigned_to_nat(4u);
v___x_997_ = l_Lean_Syntax_getArg(v___x_956_, v___x_996_);
v___x_998_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109));
v___x_999_ = l_Lean_Syntax_matchesIdent(v___x_997_, v___x_998_);
lean_dec(v___x_997_);
if (v___x_999_ == 0)
{
lean_object* v___x_1000_; lean_object* v___x_1001_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_1000_ = lean_box(0);
v___x_1001_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1001_, 0, v___x_1000_);
lean_ctor_set(v___x_1001_, 1, v_a_944_);
return v___x_1001_;
}
else
{
lean_object* v___x_1002_; lean_object* v___x_1003_; lean_object* v___x_1004_; uint8_t v___x_1005_; 
v___x_1002_ = lean_unsigned_to_nat(5u);
v___x_1003_ = l_Lean_Syntax_getArg(v___x_956_, v___x_1002_);
v___x_1004_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125));
v___x_1005_ = l_Lean_Syntax_matchesIdent(v___x_1003_, v___x_1004_);
lean_dec(v___x_1003_);
if (v___x_1005_ == 0)
{
lean_object* v___x_1006_; lean_object* v___x_1007_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_1006_ = lean_box(0);
v___x_1007_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1007_, 0, v___x_1006_);
lean_ctor_set(v___x_1007_, 1, v_a_944_);
return v___x_1007_;
}
else
{
lean_object* v___x_1008_; lean_object* v___x_1009_; lean_object* v___x_1010_; uint8_t v___x_1011_; 
v___x_1008_ = lean_unsigned_to_nat(6u);
v___x_1009_ = l_Lean_Syntax_getArg(v___x_956_, v___x_1008_);
v___x_1010_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141));
v___x_1011_ = l_Lean_Syntax_matchesIdent(v___x_1009_, v___x_1010_);
lean_dec(v___x_1009_);
if (v___x_1011_ == 0)
{
lean_object* v___x_1012_; lean_object* v___x_1013_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_1012_ = lean_box(0);
v___x_1013_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1013_, 0, v___x_1012_);
lean_ctor_set(v___x_1013_, 1, v_a_944_);
return v___x_1013_;
}
else
{
lean_object* v___x_1014_; lean_object* v___x_1015_; lean_object* v___x_1016_; uint8_t v___x_1017_; 
v___x_1014_ = lean_unsigned_to_nat(7u);
v___x_1015_ = l_Lean_Syntax_getArg(v___x_956_, v___x_1014_);
v___x_1016_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157));
v___x_1017_ = l_Lean_Syntax_matchesIdent(v___x_1015_, v___x_1016_);
lean_dec(v___x_1015_);
if (v___x_1017_ == 0)
{
lean_object* v___x_1018_; lean_object* v___x_1019_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_1018_ = lean_box(0);
v___x_1019_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1019_, 0, v___x_1018_);
lean_ctor_set(v___x_1019_, 1, v_a_944_);
return v___x_1019_;
}
else
{
lean_object* v___x_1020_; lean_object* v___x_1021_; lean_object* v___x_1022_; uint8_t v___x_1023_; 
v___x_1020_ = lean_unsigned_to_nat(8u);
v___x_1021_ = l_Lean_Syntax_getArg(v___x_956_, v___x_1020_);
v___x_1022_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173));
v___x_1023_ = l_Lean_Syntax_matchesIdent(v___x_1021_, v___x_1022_);
lean_dec(v___x_1021_);
if (v___x_1023_ == 0)
{
lean_object* v___x_1024_; lean_object* v___x_1025_; 
lean_dec(v___x_956_);
lean_dec(v___x_950_);
v___x_1024_ = lean_box(0);
v___x_1025_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1025_, 0, v___x_1024_);
lean_ctor_set(v___x_1025_, 1, v_a_944_);
return v___x_1025_;
}
else
{
lean_object* v___x_1026_; lean_object* v___x_1027_; lean_object* v___x_1028_; uint8_t v___x_1029_; 
v___x_1026_ = lean_unsigned_to_nat(9u);
v___x_1027_ = l_Lean_Syntax_getArg(v___x_956_, v___x_1026_);
lean_dec(v___x_956_);
v___x_1028_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__189));
v___x_1029_ = l_Lean_Syntax_matchesIdent(v___x_1027_, v___x_1028_);
lean_dec(v___x_1027_);
if (v___x_1029_ == 0)
{
lean_object* v___x_1030_; lean_object* v___x_1031_; 
lean_dec(v___x_950_);
v___x_1030_ = lean_box(0);
v___x_1031_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1031_, 0, v___x_1030_);
lean_ctor_set(v___x_1031_, 1, v_a_944_);
return v___x_1031_;
}
else
{
lean_object* v_ref_1032_; uint8_t v___x_1033_; lean_object* v___x_1034_; lean_object* v___x_1035_; lean_object* v___x_1036_; lean_object* v___x_1037_; lean_object* v___x_1038_; lean_object* v___x_1039_; 
v_ref_1032_ = l_Lean_replaceRef(v___x_950_, v_a_943_);
lean_dec(v___x_950_);
v___x_1033_ = 0;
v___x_1034_ = l_Lean_SourceInfo_fromRef(v_ref_1032_, v___x_1033_);
lean_dec(v_ref_1032_);
v___x_1035_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1));
v___x_1036_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__2));
lean_inc(v___x_1034_);
v___x_1037_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1037_, 0, v___x_1034_);
lean_ctor_set(v___x_1037_, 1, v___x_1036_);
v___x_1038_ = l_Lean_Syntax_node1(v___x_1034_, v___x_1035_, v___x_1037_);
v___x_1039_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1039_, 0, v___x_1038_);
lean_ctor_set(v___x_1039_, 1, v_a_944_);
return v___x_1039_;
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
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muMo__1___boxed(lean_object* v_x_1040_, lean_object* v_a_1041_, lean_object* v_a_1042_){
_start:
{
lean_object* v_res_1043_; 
v_res_1043_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muMo__1(v_x_1040_, v_a_1041_, v_a_1042_);
lean_dec(v_a_1041_);
return v_res_1043_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__1(void){
_start:
{
lean_object* v___x_1074_; lean_object* v___x_1075_; 
v___x_1074_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__0));
v___x_1075_ = l_String_toRawSubstring_x27(v___x_1074_);
return v___x_1075_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1(lean_object* v_x_1095_, lean_object* v_a_1096_, lean_object* v_a_1097_){
_start:
{
lean_object* v___x_1098_; lean_object* v___x_1099_; uint8_t v___x_1100_; 
v___x_1098_ = lean_box(0);
v___x_1099_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termXX_____00__closed__1));
lean_inc(v_x_1095_);
v___x_1100_ = l_Lean_Syntax_isOfKind(v_x_1095_, v___x_1099_);
if (v___x_1100_ == 0)
{
lean_object* v___x_1101_; lean_object* v___x_1102_; 
lean_dec(v_x_1095_);
v___x_1101_ = lean_box(1);
v___x_1102_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1102_, 0, v___x_1101_);
lean_ctor_set(v___x_1102_, 1, v_a_1097_);
return v___x_1102_;
}
else
{
lean_object* v_quotContext_1103_; lean_object* v_currMacroScope_1104_; lean_object* v_ref_1105_; lean_object* v___x_1106_; lean_object* v___x_1107_; lean_object* v___x_1108_; lean_object* v___x_1109_; uint8_t v___x_1110_; lean_object* v___x_1111_; lean_object* v___x_1112_; lean_object* v___x_1113_; lean_object* v___x_1114_; lean_object* v___x_1115_; lean_object* v___x_1116_; lean_object* v___x_1117_; lean_object* v___x_1118_; lean_object* v___x_1119_; lean_object* v___x_1120_; lean_object* v___x_1121_; lean_object* v___x_1122_; lean_object* v___x_1123_; lean_object* v___x_1124_; lean_object* v___x_1125_; lean_object* v___x_1126_; lean_object* v___x_1127_; lean_object* v___x_1128_; lean_object* v___x_1129_; lean_object* v___x_1130_; lean_object* v___x_1131_; lean_object* v___x_1132_; lean_object* v___x_1133_; lean_object* v___x_1134_; lean_object* v___x_1135_; lean_object* v___x_1136_; lean_object* v___x_1137_; lean_object* v___x_1138_; lean_object* v___x_1139_; lean_object* v___x_1140_; lean_object* v___x_1141_; lean_object* v___x_1142_; lean_object* v___x_1143_; lean_object* v___x_1144_; lean_object* v___x_1145_; lean_object* v___x_1146_; lean_object* v___x_1147_; lean_object* v___x_1148_; lean_object* v___x_1149_; lean_object* v___x_1150_; lean_object* v___x_1151_; lean_object* v___x_1152_; lean_object* v___x_1153_; lean_object* v___x_1154_; lean_object* v___x_1155_; lean_object* v___x_1156_; lean_object* v___x_1157_; lean_object* v___x_1158_; lean_object* v___x_1159_; lean_object* v___x_1160_; lean_object* v___x_1161_; lean_object* v___x_1162_; lean_object* v___x_1163_; lean_object* v___x_1164_; lean_object* v___x_1165_; lean_object* v___x_1166_; lean_object* v___x_1167_; lean_object* v___x_1168_; lean_object* v___x_1169_; lean_object* v___x_1170_; lean_object* v___x_1171_; lean_object* v___x_1172_; lean_object* v___x_1173_; lean_object* v___x_1174_; lean_object* v___x_1175_; lean_object* v___x_1176_; lean_object* v___x_1177_; lean_object* v___x_1178_; lean_object* v___x_1179_; lean_object* v___x_1180_; lean_object* v___x_1181_; lean_object* v___x_1182_; lean_object* v___x_1183_; lean_object* v___x_1184_; lean_object* v___x_1185_; lean_object* v___x_1186_; lean_object* v___x_1187_; lean_object* v___x_1188_; lean_object* v___x_1189_; lean_object* v___x_1190_; lean_object* v___x_1191_; lean_object* v___x_1192_; lean_object* v___x_1193_; lean_object* v___x_1194_; lean_object* v___x_1195_; lean_object* v___x_1196_; lean_object* v___x_1197_; lean_object* v___x_1198_; lean_object* v___x_1199_; lean_object* v___x_1200_; lean_object* v___x_1201_; lean_object* v___x_1202_; lean_object* v___x_1203_; lean_object* v___x_1204_; lean_object* v___x_1205_; lean_object* v___x_1206_; lean_object* v___x_1207_; lean_object* v___x_1208_; lean_object* v___x_1209_; 
v_quotContext_1103_ = lean_ctor_get(v_a_1096_, 1);
v_currMacroScope_1104_ = lean_ctor_get(v_a_1096_, 2);
v_ref_1105_ = lean_ctor_get(v_a_1096_, 5);
v___x_1106_ = lean_unsigned_to_nat(1u);
v___x_1107_ = l_Lean_Syntax_getArg(v_x_1095_, v___x_1106_);
v___x_1108_ = lean_unsigned_to_nat(2u);
v___x_1109_ = l_Lean_Syntax_getArg(v_x_1095_, v___x_1108_);
lean_dec(v_x_1095_);
v___x_1110_ = 0;
v___x_1111_ = l_Lean_SourceInfo_fromRef(v_ref_1105_, v___x_1110_);
v___x_1112_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
v___x_1113_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108);
v___x_1114_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109));
lean_inc_n(v_currMacroScope_1104_, 11);
lean_inc_n(v_quotContext_1103_, 11);
v___x_1115_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1114_, v_currMacroScope_1104_);
v___x_1116_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__122));
lean_inc_n(v___x_1111_, 29);
v___x_1117_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1117_, 0, v___x_1111_);
lean_ctor_set(v___x_1117_, 1, v___x_1113_);
lean_ctor_set(v___x_1117_, 2, v___x_1115_);
lean_ctor_set(v___x_1117_, 3, v___x_1116_);
v___x_1118_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__12));
v___x_1119_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65));
v___x_1120_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67));
v___x_1121_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__68));
v___x_1122_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1122_, 0, v___x_1111_);
lean_ctor_set(v___x_1122_, 1, v___x_1121_);
v___x_1123_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__70));
v___x_1124_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72);
v___x_1125_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1098_, v_currMacroScope_1104_);
v___x_1126_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__83));
v___x_1127_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1127_, 0, v___x_1111_);
lean_ctor_set(v___x_1127_, 1, v___x_1124_);
lean_ctor_set(v___x_1127_, 2, v___x_1125_);
lean_ctor_set(v___x_1127_, 3, v___x_1126_);
v___x_1128_ = l_Lean_Syntax_node1(v___x_1111_, v___x_1123_, v___x_1127_);
v___x_1129_ = l_Lean_Syntax_node2(v___x_1111_, v___x_1120_, v___x_1122_, v___x_1128_);
v___x_1130_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__1);
v___x_1131_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__2));
v___x_1132_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1131_, v_currMacroScope_1104_);
v___x_1133_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___closed__7));
v___x_1134_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1134_, 0, v___x_1111_);
lean_ctor_set(v___x_1134_, 1, v___x_1130_);
lean_ctor_set(v___x_1134_, 2, v___x_1132_);
lean_ctor_set(v___x_1134_, 3, v___x_1133_);
v___x_1135_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14);
v___x_1136_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_1137_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1136_, v_currMacroScope_1104_);
v___x_1138_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__31));
v___x_1139_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1139_, 0, v___x_1111_);
lean_ctor_set(v___x_1139_, 1, v___x_1135_);
lean_ctor_set(v___x_1139_, 2, v___x_1137_);
lean_ctor_set(v___x_1139_, 3, v___x_1138_);
v___x_1140_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33);
v___x_1141_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_1142_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1141_, v_currMacroScope_1104_);
v___x_1143_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__47));
v___x_1144_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1144_, 0, v___x_1111_);
lean_ctor_set(v___x_1144_, 1, v___x_1140_);
lean_ctor_set(v___x_1144_, 2, v___x_1142_);
lean_ctor_set(v___x_1144_, 3, v___x_1143_);
v___x_1145_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49);
v___x_1146_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_1147_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1146_, v_currMacroScope_1104_);
v___x_1148_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__63));
v___x_1149_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1149_, 0, v___x_1111_);
lean_ctor_set(v___x_1149_, 1, v___x_1145_);
lean_ctor_set(v___x_1149_, 2, v___x_1147_);
lean_ctor_set(v___x_1149_, 3, v___x_1148_);
v___x_1150_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85);
v___x_1151_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86));
v___x_1152_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1151_, v_currMacroScope_1104_);
v___x_1153_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__89));
v___x_1154_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1154_, 0, v___x_1111_);
lean_ctor_set(v___x_1154_, 1, v___x_1150_);
lean_ctor_set(v___x_1154_, 2, v___x_1152_);
lean_ctor_set(v___x_1154_, 3, v___x_1153_);
v___x_1155_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91);
v___x_1156_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_1157_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1156_, v_currMacroScope_1104_);
v___x_1158_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__105));
v___x_1159_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1159_, 0, v___x_1111_);
lean_ctor_set(v___x_1159_, 1, v___x_1155_);
lean_ctor_set(v___x_1159_, 2, v___x_1157_);
lean_ctor_set(v___x_1159_, 3, v___x_1158_);
v___x_1160_ = l_Lean_Syntax_node1(v___x_1111_, v___x_1118_, v___x_1159_);
v___x_1161_ = l_Lean_Syntax_node2(v___x_1111_, v___x_1112_, v___x_1154_, v___x_1160_);
v___x_1162_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__106));
v___x_1163_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1163_, 0, v___x_1111_);
lean_ctor_set(v___x_1163_, 1, v___x_1162_);
lean_inc_ref_n(v___x_1163_, 2);
lean_inc_n(v___x_1129_, 2);
v___x_1164_ = l_Lean_Syntax_node3(v___x_1111_, v___x_1119_, v___x_1129_, v___x_1161_, v___x_1163_);
v___x_1165_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124);
v___x_1166_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125));
v___x_1167_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1166_, v_currMacroScope_1104_);
v___x_1168_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__138));
v___x_1169_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1169_, 0, v___x_1111_);
lean_ctor_set(v___x_1169_, 1, v___x_1165_);
lean_ctor_set(v___x_1169_, 2, v___x_1167_);
lean_ctor_set(v___x_1169_, 3, v___x_1168_);
v___x_1170_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156);
v___x_1171_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157));
v___x_1172_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1171_, v_currMacroScope_1104_);
v___x_1173_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__170));
v___x_1174_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1174_, 0, v___x_1111_);
lean_ctor_set(v___x_1174_, 1, v___x_1170_);
lean_ctor_set(v___x_1174_, 2, v___x_1172_);
lean_ctor_set(v___x_1174_, 3, v___x_1173_);
v___x_1175_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172);
v___x_1176_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173));
v___x_1177_ = l_Lean_addMacroScope(v_quotContext_1103_, v___x_1176_, v_currMacroScope_1104_);
v___x_1178_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__186));
v___x_1179_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1179_, 0, v___x_1111_);
lean_ctor_set(v___x_1179_, 1, v___x_1175_);
lean_ctor_set(v___x_1179_, 2, v___x_1177_);
lean_ctor_set(v___x_1179_, 3, v___x_1178_);
v___x_1180_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__19));
v___x_1181_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__20));
v___x_1182_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1182_, 0, v___x_1111_);
lean_ctor_set(v___x_1182_, 1, v___x_1181_);
v___x_1183_ = l_Lean_Syntax_node1(v___x_1111_, v___x_1180_, v___x_1182_);
v___x_1184_ = l_Lean_Syntax_node1(v___x_1111_, v___x_1118_, v___x_1109_);
v___x_1185_ = l_Lean_Syntax_node2(v___x_1111_, v___x_1112_, v___x_1183_, v___x_1184_);
v___x_1186_ = l_Lean_Syntax_node3(v___x_1111_, v___x_1119_, v___x_1129_, v___x_1185_, v___x_1163_);
v___x_1187_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1));
v___x_1188_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__2));
v___x_1189_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1189_, 0, v___x_1111_);
lean_ctor_set(v___x_1189_, 1, v___x_1188_);
v___x_1190_ = l_Lean_Syntax_node1(v___x_1111_, v___x_1187_, v___x_1189_);
v___x_1191_ = lean_unsigned_to_nat(11u);
v___x_1192_ = lean_mk_empty_array_with_capacity(v___x_1191_);
v___x_1193_ = lean_array_push(v___x_1192_, v___x_1139_);
v___x_1194_ = lean_array_push(v___x_1193_, v___x_1144_);
v___x_1195_ = lean_array_push(v___x_1194_, v___x_1149_);
v___x_1196_ = lean_array_push(v___x_1195_, v___x_1164_);
lean_inc_ref(v___x_1117_);
v___x_1197_ = lean_array_push(v___x_1196_, v___x_1117_);
v___x_1198_ = lean_array_push(v___x_1197_, v___x_1169_);
v___x_1199_ = lean_array_push(v___x_1198_, v___x_1174_);
v___x_1200_ = lean_array_push(v___x_1199_, v___x_1179_);
v___x_1201_ = lean_array_push(v___x_1200_, v___x_1186_);
v___x_1202_ = lean_array_push(v___x_1201_, v___x_1190_);
v___x_1203_ = lean_array_push(v___x_1202_, v___x_1107_);
v___x_1204_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1204_, 0, v___x_1111_);
lean_ctor_set(v___x_1204_, 1, v___x_1118_);
lean_ctor_set(v___x_1204_, 2, v___x_1203_);
v___x_1205_ = l_Lean_Syntax_node2(v___x_1111_, v___x_1112_, v___x_1134_, v___x_1204_);
v___x_1206_ = l_Lean_Syntax_node3(v___x_1111_, v___x_1119_, v___x_1129_, v___x_1205_, v___x_1163_);
v___x_1207_ = l_Lean_Syntax_node1(v___x_1111_, v___x_1118_, v___x_1206_);
v___x_1208_ = l_Lean_Syntax_node2(v___x_1111_, v___x_1112_, v___x_1117_, v___x_1207_);
v___x_1209_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1209_, 0, v___x_1208_);
lean_ctor_set(v___x_1209_, 1, v_a_1097_);
return v___x_1209_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1___boxed(lean_object* v_x_1210_, lean_object* v_a_1211_, lean_object* v_a_1212_){
_start:
{
lean_object* v_res_1213_; 
v_res_1213_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termXX______1(v_x_1210_, v_a_1211_, v_a_1212_);
lean_dec_ref(v_a_1211_);
return v_res_1213_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__1(void){
_start:
{
lean_object* v___x_1235_; lean_object* v___x_1236_; 
v___x_1235_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__0));
v___x_1236_ = l_String_toRawSubstring_x27(v___x_1235_);
return v___x_1236_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1(lean_object* v_x_1251_, lean_object* v_a_1252_, lean_object* v_a_1253_){
_start:
{
lean_object* v___x_1254_; lean_object* v___x_1255_; uint8_t v___x_1256_; 
v___x_1254_ = lean_box(0);
v___x_1255_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__1));
lean_inc(v_x_1251_);
v___x_1256_ = l_Lean_Syntax_isOfKind(v_x_1251_, v___x_1255_);
if (v___x_1256_ == 0)
{
lean_object* v___x_1257_; lean_object* v___x_1258_; 
lean_dec(v_x_1251_);
v___x_1257_ = lean_box(1);
v___x_1258_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1258_, 0, v___x_1257_);
lean_ctor_set(v___x_1258_, 1, v_a_1253_);
return v___x_1258_;
}
else
{
lean_object* v_quotContext_1259_; lean_object* v_currMacroScope_1260_; lean_object* v_ref_1261_; lean_object* v___x_1262_; lean_object* v___x_1263_; lean_object* v___x_1264_; lean_object* v___x_1265_; uint8_t v___x_1266_; lean_object* v___x_1267_; lean_object* v___x_1268_; lean_object* v___x_1269_; lean_object* v___x_1270_; lean_object* v___x_1271_; lean_object* v___x_1272_; lean_object* v___x_1273_; lean_object* v___x_1274_; lean_object* v___x_1275_; lean_object* v___x_1276_; lean_object* v___x_1277_; lean_object* v___x_1278_; lean_object* v___x_1279_; lean_object* v___x_1280_; lean_object* v___x_1281_; lean_object* v___x_1282_; lean_object* v___x_1283_; lean_object* v___x_1284_; lean_object* v___x_1285_; lean_object* v___x_1286_; lean_object* v___x_1287_; lean_object* v___x_1288_; lean_object* v___x_1289_; lean_object* v___x_1290_; lean_object* v___x_1291_; lean_object* v___x_1292_; lean_object* v___x_1293_; lean_object* v___x_1294_; lean_object* v___x_1295_; lean_object* v___x_1296_; lean_object* v___x_1297_; lean_object* v___x_1298_; lean_object* v___x_1299_; lean_object* v___x_1300_; lean_object* v___x_1301_; lean_object* v___x_1302_; lean_object* v___x_1303_; lean_object* v___x_1304_; lean_object* v___x_1305_; lean_object* v___x_1306_; lean_object* v___x_1307_; lean_object* v___x_1308_; lean_object* v___x_1309_; lean_object* v___x_1310_; lean_object* v___x_1311_; lean_object* v___x_1312_; lean_object* v___x_1313_; lean_object* v___x_1314_; lean_object* v___x_1315_; lean_object* v___x_1316_; lean_object* v___x_1317_; lean_object* v___x_1318_; lean_object* v___x_1319_; lean_object* v___x_1320_; lean_object* v___x_1321_; lean_object* v___x_1322_; lean_object* v___x_1323_; lean_object* v___x_1324_; lean_object* v___x_1325_; lean_object* v___x_1326_; lean_object* v___x_1327_; lean_object* v___x_1328_; lean_object* v___x_1329_; lean_object* v___x_1330_; lean_object* v___x_1331_; lean_object* v___x_1332_; lean_object* v___x_1333_; lean_object* v___x_1334_; lean_object* v___x_1335_; lean_object* v___x_1336_; lean_object* v___x_1337_; lean_object* v___x_1338_; lean_object* v___x_1339_; lean_object* v___x_1340_; lean_object* v___x_1341_; lean_object* v___x_1342_; lean_object* v___x_1343_; lean_object* v___x_1344_; lean_object* v___x_1345_; lean_object* v___x_1346_; lean_object* v___x_1347_; lean_object* v___x_1348_; lean_object* v___x_1349_; lean_object* v___x_1350_; lean_object* v___x_1351_; lean_object* v___x_1352_; lean_object* v___x_1353_; lean_object* v___x_1354_; lean_object* v___x_1355_; lean_object* v___x_1356_; lean_object* v___x_1357_; lean_object* v___x_1358_; lean_object* v___x_1359_; lean_object* v___x_1360_; lean_object* v___x_1361_; lean_object* v___x_1362_; lean_object* v___x_1363_; lean_object* v___x_1364_; lean_object* v___x_1365_; lean_object* v___x_1366_; lean_object* v___x_1367_; lean_object* v___x_1368_; 
v_quotContext_1259_ = lean_ctor_get(v_a_1252_, 1);
v_currMacroScope_1260_ = lean_ctor_get(v_a_1252_, 2);
v_ref_1261_ = lean_ctor_get(v_a_1252_, 5);
v___x_1262_ = lean_unsigned_to_nat(1u);
v___x_1263_ = l_Lean_Syntax_getArg(v_x_1251_, v___x_1262_);
v___x_1264_ = lean_unsigned_to_nat(2u);
v___x_1265_ = l_Lean_Syntax_getArg(v_x_1251_, v___x_1264_);
lean_dec(v_x_1251_);
v___x_1266_ = 0;
v___x_1267_ = l_Lean_SourceInfo_fromRef(v_ref_1261_, v___x_1266_);
v___x_1268_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
v___x_1269_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__1);
v___x_1270_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__2));
lean_inc_n(v_currMacroScope_1260_, 12);
lean_inc_n(v_quotContext_1259_, 12);
v___x_1271_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1270_, v_currMacroScope_1260_);
v___x_1272_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___closed__5));
lean_inc_n(v___x_1267_, 27);
v___x_1273_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1273_, 0, v___x_1267_);
lean_ctor_set(v___x_1273_, 1, v___x_1269_);
lean_ctor_set(v___x_1273_, 2, v___x_1271_);
lean_ctor_set(v___x_1273_, 3, v___x_1272_);
v___x_1274_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__12));
v___x_1275_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14);
v___x_1276_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_1277_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1276_, v_currMacroScope_1260_);
v___x_1278_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__31));
v___x_1279_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1279_, 0, v___x_1267_);
lean_ctor_set(v___x_1279_, 1, v___x_1275_);
lean_ctor_set(v___x_1279_, 2, v___x_1277_);
lean_ctor_set(v___x_1279_, 3, v___x_1278_);
v___x_1280_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33);
v___x_1281_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_1282_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1281_, v_currMacroScope_1260_);
v___x_1283_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__47));
v___x_1284_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1284_, 0, v___x_1267_);
lean_ctor_set(v___x_1284_, 1, v___x_1280_);
lean_ctor_set(v___x_1284_, 2, v___x_1282_);
lean_ctor_set(v___x_1284_, 3, v___x_1283_);
v___x_1285_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49);
v___x_1286_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_1287_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1286_, v_currMacroScope_1260_);
v___x_1288_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__63));
v___x_1289_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1289_, 0, v___x_1267_);
lean_ctor_set(v___x_1289_, 1, v___x_1285_);
lean_ctor_set(v___x_1289_, 2, v___x_1287_);
lean_ctor_set(v___x_1289_, 3, v___x_1288_);
v___x_1290_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65));
v___x_1291_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67));
v___x_1292_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__68));
v___x_1293_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1293_, 0, v___x_1267_);
lean_ctor_set(v___x_1293_, 1, v___x_1292_);
v___x_1294_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__70));
v___x_1295_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72);
v___x_1296_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1254_, v_currMacroScope_1260_);
v___x_1297_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__83));
v___x_1298_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1298_, 0, v___x_1267_);
lean_ctor_set(v___x_1298_, 1, v___x_1295_);
lean_ctor_set(v___x_1298_, 2, v___x_1296_);
lean_ctor_set(v___x_1298_, 3, v___x_1297_);
v___x_1299_ = l_Lean_Syntax_node1(v___x_1267_, v___x_1294_, v___x_1298_);
v___x_1300_ = l_Lean_Syntax_node2(v___x_1267_, v___x_1291_, v___x_1293_, v___x_1299_);
v___x_1301_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85);
v___x_1302_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86));
v___x_1303_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1302_, v_currMacroScope_1260_);
v___x_1304_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__89));
v___x_1305_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1305_, 0, v___x_1267_);
lean_ctor_set(v___x_1305_, 1, v___x_1301_);
lean_ctor_set(v___x_1305_, 2, v___x_1303_);
lean_ctor_set(v___x_1305_, 3, v___x_1304_);
v___x_1306_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91);
v___x_1307_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_1308_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1307_, v_currMacroScope_1260_);
v___x_1309_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__105));
v___x_1310_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1310_, 0, v___x_1267_);
lean_ctor_set(v___x_1310_, 1, v___x_1306_);
lean_ctor_set(v___x_1310_, 2, v___x_1308_);
lean_ctor_set(v___x_1310_, 3, v___x_1309_);
v___x_1311_ = l_Lean_Syntax_node1(v___x_1267_, v___x_1274_, v___x_1310_);
v___x_1312_ = l_Lean_Syntax_node2(v___x_1267_, v___x_1268_, v___x_1305_, v___x_1311_);
v___x_1313_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__106));
v___x_1314_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1314_, 0, v___x_1267_);
lean_ctor_set(v___x_1314_, 1, v___x_1313_);
lean_inc_ref(v___x_1314_);
lean_inc(v___x_1300_);
v___x_1315_ = l_Lean_Syntax_node3(v___x_1267_, v___x_1290_, v___x_1300_, v___x_1312_, v___x_1314_);
v___x_1316_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108);
v___x_1317_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109));
v___x_1318_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1317_, v_currMacroScope_1260_);
v___x_1319_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__122));
v___x_1320_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1320_, 0, v___x_1267_);
lean_ctor_set(v___x_1320_, 1, v___x_1316_);
lean_ctor_set(v___x_1320_, 2, v___x_1318_);
lean_ctor_set(v___x_1320_, 3, v___x_1319_);
v___x_1321_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124);
v___x_1322_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125));
v___x_1323_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1322_, v_currMacroScope_1260_);
v___x_1324_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__138));
v___x_1325_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1325_, 0, v___x_1267_);
lean_ctor_set(v___x_1325_, 1, v___x_1321_);
lean_ctor_set(v___x_1325_, 2, v___x_1323_);
lean_ctor_set(v___x_1325_, 3, v___x_1324_);
v___x_1326_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140);
v___x_1327_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141));
v___x_1328_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1327_, v_currMacroScope_1260_);
v___x_1329_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__154));
v___x_1330_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1330_, 0, v___x_1267_);
lean_ctor_set(v___x_1330_, 1, v___x_1326_);
lean_ctor_set(v___x_1330_, 2, v___x_1328_);
lean_ctor_set(v___x_1330_, 3, v___x_1329_);
v___x_1331_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156);
v___x_1332_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157));
v___x_1333_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1332_, v_currMacroScope_1260_);
v___x_1334_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__170));
v___x_1335_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1335_, 0, v___x_1267_);
lean_ctor_set(v___x_1335_, 1, v___x_1331_);
lean_ctor_set(v___x_1335_, 2, v___x_1333_);
lean_ctor_set(v___x_1335_, 3, v___x_1334_);
v___x_1336_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172);
v___x_1337_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173));
v___x_1338_ = l_Lean_addMacroScope(v_quotContext_1259_, v___x_1337_, v_currMacroScope_1260_);
v___x_1339_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__186));
v___x_1340_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1340_, 0, v___x_1267_);
lean_ctor_set(v___x_1340_, 1, v___x_1336_);
lean_ctor_set(v___x_1340_, 2, v___x_1338_);
lean_ctor_set(v___x_1340_, 3, v___x_1339_);
v___x_1341_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__19));
v___x_1342_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__20));
v___x_1343_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1343_, 0, v___x_1267_);
lean_ctor_set(v___x_1343_, 1, v___x_1342_);
v___x_1344_ = l_Lean_Syntax_node1(v___x_1267_, v___x_1341_, v___x_1343_);
v___x_1345_ = l_Lean_Syntax_node1(v___x_1267_, v___x_1274_, v___x_1265_);
v___x_1346_ = l_Lean_Syntax_node2(v___x_1267_, v___x_1268_, v___x_1344_, v___x_1345_);
v___x_1347_ = l_Lean_Syntax_node3(v___x_1267_, v___x_1290_, v___x_1300_, v___x_1346_, v___x_1314_);
v___x_1348_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1));
v___x_1349_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__2));
v___x_1350_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1350_, 0, v___x_1267_);
lean_ctor_set(v___x_1350_, 1, v___x_1349_);
v___x_1351_ = l_Lean_Syntax_node1(v___x_1267_, v___x_1348_, v___x_1350_);
v___x_1352_ = lean_unsigned_to_nat(12u);
v___x_1353_ = lean_mk_empty_array_with_capacity(v___x_1352_);
v___x_1354_ = lean_array_push(v___x_1353_, v___x_1279_);
v___x_1355_ = lean_array_push(v___x_1354_, v___x_1284_);
v___x_1356_ = lean_array_push(v___x_1355_, v___x_1289_);
v___x_1357_ = lean_array_push(v___x_1356_, v___x_1315_);
v___x_1358_ = lean_array_push(v___x_1357_, v___x_1320_);
v___x_1359_ = lean_array_push(v___x_1358_, v___x_1325_);
v___x_1360_ = lean_array_push(v___x_1359_, v___x_1330_);
v___x_1361_ = lean_array_push(v___x_1360_, v___x_1335_);
v___x_1362_ = lean_array_push(v___x_1361_, v___x_1340_);
v___x_1363_ = lean_array_push(v___x_1362_, v___x_1347_);
v___x_1364_ = lean_array_push(v___x_1363_, v___x_1351_);
v___x_1365_ = lean_array_push(v___x_1364_, v___x_1263_);
v___x_1366_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1366_, 0, v___x_1267_);
lean_ctor_set(v___x_1366_, 1, v___x_1274_);
lean_ctor_set(v___x_1366_, 2, v___x_1365_);
v___x_1367_ = l_Lean_Syntax_node2(v___x_1267_, v___x_1268_, v___x_1273_, v___x_1366_);
v___x_1368_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1368_, 0, v___x_1367_);
lean_ctor_set(v___x_1368_, 1, v_a_1253_);
return v___x_1368_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1___boxed(lean_object* v_x_1369_, lean_object* v_a_1370_, lean_object* v_a_1371_){
_start:
{
lean_object* v_res_1372_; 
v_res_1372_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termDD______1(v_x_1369_, v_a_1370_, v_a_1371_);
lean_dec_ref(v_a_1370_);
return v_res_1372_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__d2M__1(lean_object* v_x_1373_, lean_object* v_a_1374_, lean_object* v_a_1375_){
_start:
{
lean_object* v___x_1376_; uint8_t v___x_1377_; 
v___x_1376_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
lean_inc(v_x_1373_);
v___x_1377_ = l_Lean_Syntax_isOfKind(v_x_1373_, v___x_1376_);
if (v___x_1377_ == 0)
{
lean_object* v___x_1378_; lean_object* v___x_1379_; 
lean_dec(v_x_1373_);
v___x_1378_ = lean_box(0);
v___x_1379_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1379_, 0, v___x_1378_);
lean_ctor_set(v___x_1379_, 1, v_a_1375_);
return v___x_1379_;
}
else
{
lean_object* v___x_1380_; lean_object* v___x_1381_; lean_object* v___x_1382_; uint8_t v___x_1383_; 
v___x_1380_ = lean_unsigned_to_nat(0u);
v___x_1381_ = l_Lean_Syntax_getArg(v_x_1373_, v___x_1380_);
v___x_1382_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__1));
lean_inc(v___x_1381_);
v___x_1383_ = l_Lean_Syntax_isOfKind(v___x_1381_, v___x_1382_);
if (v___x_1383_ == 0)
{
lean_object* v___x_1384_; lean_object* v___x_1385_; 
lean_dec(v___x_1381_);
lean_dec(v_x_1373_);
v___x_1384_ = lean_box(0);
v___x_1385_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1385_, 0, v___x_1384_);
lean_ctor_set(v___x_1385_, 1, v_a_1375_);
return v___x_1385_;
}
else
{
lean_object* v___x_1386_; lean_object* v___x_1387_; lean_object* v___x_1388_; uint8_t v___x_1389_; 
v___x_1386_ = lean_unsigned_to_nat(1u);
v___x_1387_ = l_Lean_Syntax_getArg(v_x_1373_, v___x_1386_);
lean_dec(v_x_1373_);
v___x_1388_ = lean_unsigned_to_nat(12u);
lean_inc(v___x_1387_);
v___x_1389_ = l_Lean_Syntax_matchesNull(v___x_1387_, v___x_1388_);
if (v___x_1389_ == 0)
{
lean_object* v___x_1390_; lean_object* v___x_1391_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1390_ = lean_box(0);
v___x_1391_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1391_, 0, v___x_1390_);
lean_ctor_set(v___x_1391_, 1, v_a_1375_);
return v___x_1391_;
}
else
{
lean_object* v___x_1392_; lean_object* v___x_1393_; uint8_t v___x_1394_; 
v___x_1392_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1380_);
v___x_1393_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_1394_ = l_Lean_Syntax_matchesIdent(v___x_1392_, v___x_1393_);
lean_dec(v___x_1392_);
if (v___x_1394_ == 0)
{
lean_object* v___x_1395_; lean_object* v___x_1396_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1395_ = lean_box(0);
v___x_1396_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1396_, 0, v___x_1395_);
lean_ctor_set(v___x_1396_, 1, v_a_1375_);
return v___x_1396_;
}
else
{
lean_object* v___x_1397_; lean_object* v___x_1398_; uint8_t v___x_1399_; 
v___x_1397_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1386_);
v___x_1398_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_1399_ = l_Lean_Syntax_matchesIdent(v___x_1397_, v___x_1398_);
lean_dec(v___x_1397_);
if (v___x_1399_ == 0)
{
lean_object* v___x_1400_; lean_object* v___x_1401_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1400_ = lean_box(0);
v___x_1401_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1401_, 0, v___x_1400_);
lean_ctor_set(v___x_1401_, 1, v_a_1375_);
return v___x_1401_;
}
else
{
lean_object* v___x_1402_; lean_object* v___x_1403_; lean_object* v___x_1404_; uint8_t v___x_1405_; 
v___x_1402_ = lean_unsigned_to_nat(2u);
v___x_1403_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1402_);
v___x_1404_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_1405_ = l_Lean_Syntax_matchesIdent(v___x_1403_, v___x_1404_);
lean_dec(v___x_1403_);
if (v___x_1405_ == 0)
{
lean_object* v___x_1406_; lean_object* v___x_1407_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1406_ = lean_box(0);
v___x_1407_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1407_, 0, v___x_1406_);
lean_ctor_set(v___x_1407_, 1, v_a_1375_);
return v___x_1407_;
}
else
{
lean_object* v___x_1408_; lean_object* v___x_1409_; uint8_t v___x_1410_; 
v___x_1408_ = lean_unsigned_to_nat(3u);
v___x_1409_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1408_);
lean_inc(v___x_1409_);
v___x_1410_ = l_Lean_Syntax_isOfKind(v___x_1409_, v___x_1376_);
if (v___x_1410_ == 0)
{
lean_object* v___x_1411_; lean_object* v___x_1412_; 
lean_dec(v___x_1409_);
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1411_ = lean_box(0);
v___x_1412_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1412_, 0, v___x_1411_);
lean_ctor_set(v___x_1412_, 1, v_a_1375_);
return v___x_1412_;
}
else
{
lean_object* v___x_1413_; lean_object* v___x_1414_; uint8_t v___x_1415_; 
v___x_1413_ = l_Lean_Syntax_getArg(v___x_1409_, v___x_1380_);
v___x_1414_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86));
v___x_1415_ = l_Lean_Syntax_matchesIdent(v___x_1413_, v___x_1414_);
lean_dec(v___x_1413_);
if (v___x_1415_ == 0)
{
lean_object* v___x_1416_; lean_object* v___x_1417_; 
lean_dec(v___x_1409_);
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1416_ = lean_box(0);
v___x_1417_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1417_, 0, v___x_1416_);
lean_ctor_set(v___x_1417_, 1, v_a_1375_);
return v___x_1417_;
}
else
{
lean_object* v___x_1418_; uint8_t v___x_1419_; 
v___x_1418_ = l_Lean_Syntax_getArg(v___x_1409_, v___x_1386_);
lean_dec(v___x_1409_);
lean_inc(v___x_1418_);
v___x_1419_ = l_Lean_Syntax_matchesNull(v___x_1418_, v___x_1386_);
if (v___x_1419_ == 0)
{
lean_object* v___x_1420_; lean_object* v___x_1421_; 
lean_dec(v___x_1418_);
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1420_ = lean_box(0);
v___x_1421_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1421_, 0, v___x_1420_);
lean_ctor_set(v___x_1421_, 1, v_a_1375_);
return v___x_1421_;
}
else
{
lean_object* v___x_1422_; lean_object* v___x_1423_; uint8_t v___x_1424_; 
v___x_1422_ = l_Lean_Syntax_getArg(v___x_1418_, v___x_1380_);
lean_dec(v___x_1418_);
v___x_1423_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_1424_ = l_Lean_Syntax_matchesIdent(v___x_1422_, v___x_1423_);
lean_dec(v___x_1422_);
if (v___x_1424_ == 0)
{
lean_object* v___x_1425_; lean_object* v___x_1426_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1425_ = lean_box(0);
v___x_1426_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1426_, 0, v___x_1425_);
lean_ctor_set(v___x_1426_, 1, v_a_1375_);
return v___x_1426_;
}
else
{
lean_object* v___x_1427_; lean_object* v___x_1428_; lean_object* v___x_1429_; uint8_t v___x_1430_; 
v___x_1427_ = lean_unsigned_to_nat(4u);
v___x_1428_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1427_);
v___x_1429_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109));
v___x_1430_ = l_Lean_Syntax_matchesIdent(v___x_1428_, v___x_1429_);
lean_dec(v___x_1428_);
if (v___x_1430_ == 0)
{
lean_object* v___x_1431_; lean_object* v___x_1432_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1431_ = lean_box(0);
v___x_1432_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1432_, 0, v___x_1431_);
lean_ctor_set(v___x_1432_, 1, v_a_1375_);
return v___x_1432_;
}
else
{
lean_object* v___x_1433_; lean_object* v___x_1434_; lean_object* v___x_1435_; uint8_t v___x_1436_; 
v___x_1433_ = lean_unsigned_to_nat(5u);
v___x_1434_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1433_);
v___x_1435_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125));
v___x_1436_ = l_Lean_Syntax_matchesIdent(v___x_1434_, v___x_1435_);
lean_dec(v___x_1434_);
if (v___x_1436_ == 0)
{
lean_object* v___x_1437_; lean_object* v___x_1438_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1437_ = lean_box(0);
v___x_1438_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1438_, 0, v___x_1437_);
lean_ctor_set(v___x_1438_, 1, v_a_1375_);
return v___x_1438_;
}
else
{
lean_object* v___x_1439_; lean_object* v___x_1440_; lean_object* v___x_1441_; uint8_t v___x_1442_; 
v___x_1439_ = lean_unsigned_to_nat(6u);
v___x_1440_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1439_);
v___x_1441_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141));
v___x_1442_ = l_Lean_Syntax_matchesIdent(v___x_1440_, v___x_1441_);
lean_dec(v___x_1440_);
if (v___x_1442_ == 0)
{
lean_object* v___x_1443_; lean_object* v___x_1444_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1443_ = lean_box(0);
v___x_1444_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1444_, 0, v___x_1443_);
lean_ctor_set(v___x_1444_, 1, v_a_1375_);
return v___x_1444_;
}
else
{
lean_object* v___x_1445_; lean_object* v___x_1446_; lean_object* v___x_1447_; uint8_t v___x_1448_; 
v___x_1445_ = lean_unsigned_to_nat(7u);
v___x_1446_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1445_);
v___x_1447_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157));
v___x_1448_ = l_Lean_Syntax_matchesIdent(v___x_1446_, v___x_1447_);
lean_dec(v___x_1446_);
if (v___x_1448_ == 0)
{
lean_object* v___x_1449_; lean_object* v___x_1450_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1449_ = lean_box(0);
v___x_1450_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1450_, 0, v___x_1449_);
lean_ctor_set(v___x_1450_, 1, v_a_1375_);
return v___x_1450_;
}
else
{
lean_object* v___x_1451_; lean_object* v___x_1452_; lean_object* v___x_1453_; uint8_t v___x_1454_; 
v___x_1451_ = lean_unsigned_to_nat(8u);
v___x_1452_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1451_);
v___x_1453_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173));
v___x_1454_ = l_Lean_Syntax_matchesIdent(v___x_1452_, v___x_1453_);
lean_dec(v___x_1452_);
if (v___x_1454_ == 0)
{
lean_object* v___x_1455_; lean_object* v___x_1456_; 
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1455_ = lean_box(0);
v___x_1456_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1456_, 0, v___x_1455_);
lean_ctor_set(v___x_1456_, 1, v_a_1375_);
return v___x_1456_;
}
else
{
lean_object* v___x_1457_; lean_object* v___x_1458_; uint8_t v___x_1459_; 
v___x_1457_ = lean_unsigned_to_nat(9u);
v___x_1458_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1457_);
lean_inc(v___x_1458_);
v___x_1459_ = l_Lean_Syntax_isOfKind(v___x_1458_, v___x_1376_);
if (v___x_1459_ == 0)
{
lean_object* v___x_1460_; lean_object* v___x_1461_; 
lean_dec(v___x_1458_);
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1460_ = lean_box(0);
v___x_1461_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1461_, 0, v___x_1460_);
lean_ctor_set(v___x_1461_, 1, v_a_1375_);
return v___x_1461_;
}
else
{
lean_object* v___x_1462_; lean_object* v___x_1463_; uint8_t v___x_1464_; 
v___x_1462_ = l_Lean_Syntax_getArg(v___x_1458_, v___x_1380_);
v___x_1463_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termRW___closed__19));
v___x_1464_ = l_Lean_Syntax_isOfKind(v___x_1462_, v___x_1463_);
if (v___x_1464_ == 0)
{
lean_object* v___x_1465_; lean_object* v___x_1466_; 
lean_dec(v___x_1458_);
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1465_ = lean_box(0);
v___x_1466_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1466_, 0, v___x_1465_);
lean_ctor_set(v___x_1466_, 1, v_a_1375_);
return v___x_1466_;
}
else
{
lean_object* v___x_1467_; uint8_t v___x_1468_; 
v___x_1467_ = l_Lean_Syntax_getArg(v___x_1458_, v___x_1386_);
lean_dec(v___x_1458_);
lean_inc(v___x_1467_);
v___x_1468_ = l_Lean_Syntax_matchesNull(v___x_1467_, v___x_1386_);
if (v___x_1468_ == 0)
{
lean_object* v___x_1469_; lean_object* v___x_1470_; 
lean_dec(v___x_1467_);
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1469_ = lean_box(0);
v___x_1470_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1470_, 0, v___x_1469_);
lean_ctor_set(v___x_1470_, 1, v_a_1375_);
return v___x_1470_;
}
else
{
lean_object* v___x_1471_; lean_object* v___x_1472_; lean_object* v___x_1473_; uint8_t v___x_1474_; 
v___x_1471_ = lean_unsigned_to_nat(10u);
v___x_1472_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1471_);
v___x_1473_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1));
v___x_1474_ = l_Lean_Syntax_isOfKind(v___x_1472_, v___x_1473_);
if (v___x_1474_ == 0)
{
lean_object* v___x_1475_; lean_object* v___x_1476_; 
lean_dec(v___x_1467_);
lean_dec(v___x_1387_);
lean_dec(v___x_1381_);
v___x_1475_ = lean_box(0);
v___x_1476_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1476_, 0, v___x_1475_);
lean_ctor_set(v___x_1476_, 1, v_a_1375_);
return v___x_1476_;
}
else
{
lean_object* v___x_1477_; lean_object* v___x_1478_; lean_object* v___x_1479_; lean_object* v_ref_1480_; uint8_t v___x_1481_; lean_object* v___x_1482_; lean_object* v___x_1483_; lean_object* v___x_1484_; lean_object* v___x_1485_; lean_object* v___x_1486_; lean_object* v___x_1487_; 
v___x_1477_ = l_Lean_Syntax_getArg(v___x_1467_, v___x_1380_);
lean_dec(v___x_1467_);
v___x_1478_ = lean_unsigned_to_nat(11u);
v___x_1479_ = l_Lean_Syntax_getArg(v___x_1387_, v___x_1478_);
lean_dec(v___x_1387_);
v_ref_1480_ = l_Lean_replaceRef(v___x_1381_, v_a_1374_);
lean_dec(v___x_1381_);
v___x_1481_ = 0;
v___x_1482_ = l_Lean_SourceInfo_fromRef(v_ref_1480_, v___x_1481_);
lean_dec(v_ref_1480_);
v___x_1483_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__1));
v___x_1484_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termDD_____00__closed__2));
lean_inc(v___x_1482_);
v___x_1485_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1485_, 0, v___x_1482_);
lean_ctor_set(v___x_1485_, 1, v___x_1484_);
v___x_1486_ = l_Lean_Syntax_node3(v___x_1482_, v___x_1483_, v___x_1485_, v___x_1479_, v___x_1477_);
v___x_1487_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1487_, 0, v___x_1486_);
lean_ctor_set(v___x_1487_, 1, v_a_1375_);
return v___x_1487_;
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
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__d2M__1___boxed(lean_object* v_x_1488_, lean_object* v_a_1489_, lean_object* v_a_1490_){
_start:
{
lean_object* v_res_1491_; 
v_res_1491_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__d2M__1(v_x_1488_, v_a_1489_, v_a_1490_);
lean_dec(v_a_1489_);
return v_res_1491_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__1(void){
_start:
{
lean_object* v___x_1505_; lean_object* v___x_1506_; 
v___x_1505_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__0));
v___x_1506_ = l_String_toRawSubstring_x27(v___x_1505_);
return v___x_1506_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1(lean_object* v_x_1521_, lean_object* v_a_1522_, lean_object* v_a_1523_){
_start:
{
lean_object* v___x_1524_; lean_object* v___x_1525_; uint8_t v___x_1526_; 
v___x_1524_ = lean_box(0);
v___x_1525_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__1));
v___x_1526_ = l_Lean_Syntax_isOfKind(v_x_1521_, v___x_1525_);
if (v___x_1526_ == 0)
{
lean_object* v___x_1527_; lean_object* v___x_1528_; 
v___x_1527_ = lean_box(1);
v___x_1528_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1528_, 0, v___x_1527_);
lean_ctor_set(v___x_1528_, 1, v_a_1523_);
return v___x_1528_;
}
else
{
lean_object* v_quotContext_1529_; lean_object* v_currMacroScope_1530_; lean_object* v_ref_1531_; uint8_t v___x_1532_; lean_object* v___x_1533_; lean_object* v___x_1534_; lean_object* v___x_1535_; lean_object* v___x_1536_; lean_object* v___x_1537_; lean_object* v___x_1538_; lean_object* v___x_1539_; lean_object* v___x_1540_; lean_object* v___x_1541_; lean_object* v___x_1542_; lean_object* v___x_1543_; lean_object* v___x_1544_; lean_object* v___x_1545_; lean_object* v___x_1546_; lean_object* v___x_1547_; lean_object* v___x_1548_; lean_object* v___x_1549_; lean_object* v___x_1550_; lean_object* v___x_1551_; lean_object* v___x_1552_; lean_object* v___x_1553_; lean_object* v___x_1554_; lean_object* v___x_1555_; lean_object* v___x_1556_; lean_object* v___x_1557_; lean_object* v___x_1558_; lean_object* v___x_1559_; lean_object* v___x_1560_; lean_object* v___x_1561_; lean_object* v___x_1562_; lean_object* v___x_1563_; lean_object* v___x_1564_; lean_object* v___x_1565_; lean_object* v___x_1566_; lean_object* v___x_1567_; lean_object* v___x_1568_; lean_object* v___x_1569_; lean_object* v___x_1570_; lean_object* v___x_1571_; lean_object* v___x_1572_; lean_object* v___x_1573_; lean_object* v___x_1574_; lean_object* v___x_1575_; lean_object* v___x_1576_; lean_object* v___x_1577_; lean_object* v___x_1578_; lean_object* v___x_1579_; lean_object* v___x_1580_; lean_object* v___x_1581_; lean_object* v___x_1582_; lean_object* v___x_1583_; lean_object* v___x_1584_; lean_object* v___x_1585_; lean_object* v___x_1586_; lean_object* v___x_1587_; lean_object* v___x_1588_; 
v_quotContext_1529_ = lean_ctor_get(v_a_1522_, 1);
v_currMacroScope_1530_ = lean_ctor_get(v_a_1522_, 2);
v_ref_1531_ = lean_ctor_get(v_a_1522_, 5);
v___x_1532_ = 0;
v___x_1533_ = l_Lean_SourceInfo_fromRef(v_ref_1531_, v___x_1532_);
v___x_1534_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
v___x_1535_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__1);
v___x_1536_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__2));
lean_inc_n(v_currMacroScope_1530_, 7);
lean_inc_n(v_quotContext_1529_, 7);
v___x_1537_ = l_Lean_addMacroScope(v_quotContext_1529_, v___x_1536_, v_currMacroScope_1530_);
v___x_1538_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___closed__5));
lean_inc_n(v___x_1533_, 17);
v___x_1539_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1539_, 0, v___x_1533_);
lean_ctor_set(v___x_1539_, 1, v___x_1535_);
lean_ctor_set(v___x_1539_, 2, v___x_1537_);
lean_ctor_set(v___x_1539_, 3, v___x_1538_);
v___x_1540_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__12));
v___x_1541_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14);
v___x_1542_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_1543_ = l_Lean_addMacroScope(v_quotContext_1529_, v___x_1542_, v_currMacroScope_1530_);
v___x_1544_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__31));
v___x_1545_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1545_, 0, v___x_1533_);
lean_ctor_set(v___x_1545_, 1, v___x_1541_);
lean_ctor_set(v___x_1545_, 2, v___x_1543_);
lean_ctor_set(v___x_1545_, 3, v___x_1544_);
v___x_1546_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33);
v___x_1547_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_1548_ = l_Lean_addMacroScope(v_quotContext_1529_, v___x_1547_, v_currMacroScope_1530_);
v___x_1549_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__47));
v___x_1550_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1550_, 0, v___x_1533_);
lean_ctor_set(v___x_1550_, 1, v___x_1546_);
lean_ctor_set(v___x_1550_, 2, v___x_1548_);
lean_ctor_set(v___x_1550_, 3, v___x_1549_);
v___x_1551_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49);
v___x_1552_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_1553_ = l_Lean_addMacroScope(v_quotContext_1529_, v___x_1552_, v_currMacroScope_1530_);
v___x_1554_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__63));
v___x_1555_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1555_, 0, v___x_1533_);
lean_ctor_set(v___x_1555_, 1, v___x_1551_);
lean_ctor_set(v___x_1555_, 2, v___x_1553_);
lean_ctor_set(v___x_1555_, 3, v___x_1554_);
v___x_1556_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__65));
v___x_1557_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__67));
v___x_1558_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__68));
v___x_1559_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1559_, 0, v___x_1533_);
lean_ctor_set(v___x_1559_, 1, v___x_1558_);
v___x_1560_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__70));
v___x_1561_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__72);
v___x_1562_ = l_Lean_addMacroScope(v_quotContext_1529_, v___x_1524_, v_currMacroScope_1530_);
v___x_1563_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__83));
v___x_1564_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1564_, 0, v___x_1533_);
lean_ctor_set(v___x_1564_, 1, v___x_1561_);
lean_ctor_set(v___x_1564_, 2, v___x_1562_);
lean_ctor_set(v___x_1564_, 3, v___x_1563_);
v___x_1565_ = l_Lean_Syntax_node1(v___x_1533_, v___x_1560_, v___x_1564_);
v___x_1566_ = l_Lean_Syntax_node2(v___x_1533_, v___x_1557_, v___x_1559_, v___x_1565_);
v___x_1567_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__85);
v___x_1568_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86));
v___x_1569_ = l_Lean_addMacroScope(v_quotContext_1529_, v___x_1568_, v_currMacroScope_1530_);
v___x_1570_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__89));
v___x_1571_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1571_, 0, v___x_1533_);
lean_ctor_set(v___x_1571_, 1, v___x_1567_);
lean_ctor_set(v___x_1571_, 2, v___x_1569_);
lean_ctor_set(v___x_1571_, 3, v___x_1570_);
v___x_1572_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91);
v___x_1573_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_1574_ = l_Lean_addMacroScope(v_quotContext_1529_, v___x_1573_, v_currMacroScope_1530_);
v___x_1575_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__105));
v___x_1576_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1576_, 0, v___x_1533_);
lean_ctor_set(v___x_1576_, 1, v___x_1572_);
lean_ctor_set(v___x_1576_, 2, v___x_1574_);
lean_ctor_set(v___x_1576_, 3, v___x_1575_);
v___x_1577_ = l_Lean_Syntax_node1(v___x_1533_, v___x_1540_, v___x_1576_);
v___x_1578_ = l_Lean_Syntax_node2(v___x_1533_, v___x_1534_, v___x_1571_, v___x_1577_);
v___x_1579_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__106));
v___x_1580_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1580_, 0, v___x_1533_);
lean_ctor_set(v___x_1580_, 1, v___x_1579_);
v___x_1581_ = l_Lean_Syntax_node3(v___x_1533_, v___x_1556_, v___x_1566_, v___x_1578_, v___x_1580_);
v___x_1582_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1));
v___x_1583_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__2));
v___x_1584_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1584_, 0, v___x_1533_);
lean_ctor_set(v___x_1584_, 1, v___x_1583_);
v___x_1585_ = l_Lean_Syntax_node1(v___x_1533_, v___x_1582_, v___x_1584_);
v___x_1586_ = l_Lean_Syntax_node5(v___x_1533_, v___x_1540_, v___x_1545_, v___x_1550_, v___x_1555_, v___x_1581_, v___x_1585_);
v___x_1587_ = l_Lean_Syntax_node2(v___x_1533_, v___x_1534_, v___x_1539_, v___x_1586_);
v___x_1588_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1588_, 0, v___x_1587_);
lean_ctor_set(v___x_1588_, 1, v_a_1523_);
return v___x_1588_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1___boxed(lean_object* v_x_1589_, lean_object* v_a_1590_, lean_object* v_a_1591_){
_start:
{
lean_object* v_res_1592_; 
v_res_1592_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termCC__1(v_x_1589_, v_a_1590_, v_a_1591_);
lean_dec_ref(v_a_1590_);
return v_res_1592_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__core__1(lean_object* v_x_1593_, lean_object* v_a_1594_, lean_object* v_a_1595_){
_start:
{
lean_object* v___x_1596_; uint8_t v___x_1597_; 
v___x_1596_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
lean_inc(v_x_1593_);
v___x_1597_ = l_Lean_Syntax_isOfKind(v_x_1593_, v___x_1596_);
if (v___x_1597_ == 0)
{
lean_object* v___x_1598_; lean_object* v___x_1599_; 
lean_dec(v_x_1593_);
v___x_1598_ = lean_box(0);
v___x_1599_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1599_, 0, v___x_1598_);
lean_ctor_set(v___x_1599_, 1, v_a_1595_);
return v___x_1599_;
}
else
{
lean_object* v___x_1600_; lean_object* v___x_1601_; lean_object* v___x_1602_; uint8_t v___x_1603_; 
v___x_1600_ = lean_unsigned_to_nat(0u);
v___x_1601_ = l_Lean_Syntax_getArg(v_x_1593_, v___x_1600_);
v___x_1602_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__1));
lean_inc(v___x_1601_);
v___x_1603_ = l_Lean_Syntax_isOfKind(v___x_1601_, v___x_1602_);
if (v___x_1603_ == 0)
{
lean_object* v___x_1604_; lean_object* v___x_1605_; 
lean_dec(v___x_1601_);
lean_dec(v_x_1593_);
v___x_1604_ = lean_box(0);
v___x_1605_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1605_, 0, v___x_1604_);
lean_ctor_set(v___x_1605_, 1, v_a_1595_);
return v___x_1605_;
}
else
{
lean_object* v___x_1606_; lean_object* v___x_1607_; lean_object* v___x_1608_; uint8_t v___x_1609_; 
v___x_1606_ = lean_unsigned_to_nat(1u);
v___x_1607_ = l_Lean_Syntax_getArg(v_x_1593_, v___x_1606_);
lean_dec(v_x_1593_);
v___x_1608_ = lean_unsigned_to_nat(5u);
lean_inc(v___x_1607_);
v___x_1609_ = l_Lean_Syntax_matchesNull(v___x_1607_, v___x_1608_);
if (v___x_1609_ == 0)
{
lean_object* v___x_1610_; lean_object* v___x_1611_; 
lean_dec(v___x_1607_);
lean_dec(v___x_1601_);
v___x_1610_ = lean_box(0);
v___x_1611_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1611_, 0, v___x_1610_);
lean_ctor_set(v___x_1611_, 1, v_a_1595_);
return v___x_1611_;
}
else
{
lean_object* v___x_1612_; lean_object* v___x_1613_; uint8_t v___x_1614_; 
v___x_1612_ = l_Lean_Syntax_getArg(v___x_1607_, v___x_1600_);
v___x_1613_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_1614_ = l_Lean_Syntax_matchesIdent(v___x_1612_, v___x_1613_);
lean_dec(v___x_1612_);
if (v___x_1614_ == 0)
{
lean_object* v___x_1615_; lean_object* v___x_1616_; 
lean_dec(v___x_1607_);
lean_dec(v___x_1601_);
v___x_1615_ = lean_box(0);
v___x_1616_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1616_, 0, v___x_1615_);
lean_ctor_set(v___x_1616_, 1, v_a_1595_);
return v___x_1616_;
}
else
{
lean_object* v___x_1617_; lean_object* v___x_1618_; uint8_t v___x_1619_; 
v___x_1617_ = l_Lean_Syntax_getArg(v___x_1607_, v___x_1606_);
v___x_1618_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_1619_ = l_Lean_Syntax_matchesIdent(v___x_1617_, v___x_1618_);
lean_dec(v___x_1617_);
if (v___x_1619_ == 0)
{
lean_object* v___x_1620_; lean_object* v___x_1621_; 
lean_dec(v___x_1607_);
lean_dec(v___x_1601_);
v___x_1620_ = lean_box(0);
v___x_1621_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1621_, 0, v___x_1620_);
lean_ctor_set(v___x_1621_, 1, v_a_1595_);
return v___x_1621_;
}
else
{
lean_object* v___x_1622_; lean_object* v___x_1623_; lean_object* v___x_1624_; uint8_t v___x_1625_; 
v___x_1622_ = lean_unsigned_to_nat(2u);
v___x_1623_ = l_Lean_Syntax_getArg(v___x_1607_, v___x_1622_);
v___x_1624_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_1625_ = l_Lean_Syntax_matchesIdent(v___x_1623_, v___x_1624_);
lean_dec(v___x_1623_);
if (v___x_1625_ == 0)
{
lean_object* v___x_1626_; lean_object* v___x_1627_; 
lean_dec(v___x_1607_);
lean_dec(v___x_1601_);
v___x_1626_ = lean_box(0);
v___x_1627_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1627_, 0, v___x_1626_);
lean_ctor_set(v___x_1627_, 1, v_a_1595_);
return v___x_1627_;
}
else
{
lean_object* v___x_1628_; lean_object* v___x_1629_; uint8_t v___x_1630_; 
v___x_1628_ = lean_unsigned_to_nat(3u);
v___x_1629_ = l_Lean_Syntax_getArg(v___x_1607_, v___x_1628_);
lean_inc(v___x_1629_);
v___x_1630_ = l_Lean_Syntax_isOfKind(v___x_1629_, v___x_1596_);
if (v___x_1630_ == 0)
{
lean_object* v___x_1631_; lean_object* v___x_1632_; 
lean_dec(v___x_1629_);
lean_dec(v___x_1607_);
lean_dec(v___x_1601_);
v___x_1631_ = lean_box(0);
v___x_1632_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1632_, 0, v___x_1631_);
lean_ctor_set(v___x_1632_, 1, v_a_1595_);
return v___x_1632_;
}
else
{
lean_object* v___x_1633_; lean_object* v___x_1634_; uint8_t v___x_1635_; 
v___x_1633_ = l_Lean_Syntax_getArg(v___x_1629_, v___x_1600_);
v___x_1634_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__86));
v___x_1635_ = l_Lean_Syntax_matchesIdent(v___x_1633_, v___x_1634_);
lean_dec(v___x_1633_);
if (v___x_1635_ == 0)
{
lean_object* v___x_1636_; lean_object* v___x_1637_; 
lean_dec(v___x_1629_);
lean_dec(v___x_1607_);
lean_dec(v___x_1601_);
v___x_1636_ = lean_box(0);
v___x_1637_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1637_, 0, v___x_1636_);
lean_ctor_set(v___x_1637_, 1, v_a_1595_);
return v___x_1637_;
}
else
{
lean_object* v___x_1638_; uint8_t v___x_1639_; 
v___x_1638_ = l_Lean_Syntax_getArg(v___x_1629_, v___x_1606_);
lean_dec(v___x_1629_);
lean_inc(v___x_1638_);
v___x_1639_ = l_Lean_Syntax_matchesNull(v___x_1638_, v___x_1606_);
if (v___x_1639_ == 0)
{
lean_object* v___x_1640_; lean_object* v___x_1641_; 
lean_dec(v___x_1638_);
lean_dec(v___x_1607_);
lean_dec(v___x_1601_);
v___x_1640_ = lean_box(0);
v___x_1641_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1641_, 0, v___x_1640_);
lean_ctor_set(v___x_1641_, 1, v_a_1595_);
return v___x_1641_;
}
else
{
lean_object* v___x_1642_; lean_object* v___x_1643_; uint8_t v___x_1644_; 
v___x_1642_ = l_Lean_Syntax_getArg(v___x_1638_, v___x_1600_);
lean_dec(v___x_1638_);
v___x_1643_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_1644_ = l_Lean_Syntax_matchesIdent(v___x_1642_, v___x_1643_);
lean_dec(v___x_1642_);
if (v___x_1644_ == 0)
{
lean_object* v___x_1645_; lean_object* v___x_1646_; 
lean_dec(v___x_1607_);
lean_dec(v___x_1601_);
v___x_1645_ = lean_box(0);
v___x_1646_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1646_, 0, v___x_1645_);
lean_ctor_set(v___x_1646_, 1, v_a_1595_);
return v___x_1646_;
}
else
{
lean_object* v___x_1647_; lean_object* v___x_1648_; lean_object* v___x_1649_; uint8_t v___x_1650_; 
v___x_1647_ = lean_unsigned_to_nat(4u);
v___x_1648_ = l_Lean_Syntax_getArg(v___x_1607_, v___x_1647_);
lean_dec(v___x_1607_);
v___x_1649_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termMO___closed__1));
v___x_1650_ = l_Lean_Syntax_isOfKind(v___x_1648_, v___x_1649_);
if (v___x_1650_ == 0)
{
lean_object* v___x_1651_; lean_object* v___x_1652_; 
lean_dec(v___x_1601_);
v___x_1651_ = lean_box(0);
v___x_1652_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1652_, 0, v___x_1651_);
lean_ctor_set(v___x_1652_, 1, v_a_1595_);
return v___x_1652_;
}
else
{
lean_object* v_ref_1653_; uint8_t v___x_1654_; lean_object* v___x_1655_; lean_object* v___x_1656_; lean_object* v___x_1657_; lean_object* v___x_1658_; lean_object* v___x_1659_; lean_object* v___x_1660_; 
v_ref_1653_ = l_Lean_replaceRef(v___x_1601_, v_a_1594_);
lean_dec(v___x_1601_);
v___x_1654_ = 0;
v___x_1655_ = l_Lean_SourceInfo_fromRef(v_ref_1653_, v___x_1654_);
lean_dec(v_ref_1653_);
v___x_1656_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__1));
v___x_1657_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termCC___closed__2));
lean_inc(v___x_1655_);
v___x_1658_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1658_, 0, v___x_1655_);
lean_ctor_set(v___x_1658_, 1, v___x_1657_);
v___x_1659_ = l_Lean_Syntax_node1(v___x_1655_, v___x_1656_, v___x_1658_);
v___x_1660_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1660_, 0, v___x_1659_);
lean_ctor_set(v___x_1660_, 1, v_a_1595_);
return v___x_1660_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__core__1___boxed(lean_object* v_x_1661_, lean_object* v_a_1662_, lean_object* v_a_1663_){
_start:
{
lean_object* v_res_1664_; 
v_res_1664_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__core__1(v_x_1661_, v_a_1662_, v_a_1663_);
lean_dec(v_a_1662_);
return v_res_1664_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__1(void){
_start:
{
lean_object* v___x_1678_; lean_object* v___x_1679_; 
v___x_1678_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__0));
v___x_1679_ = l_String_toRawSubstring_x27(v___x_1678_);
return v___x_1679_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1(lean_object* v_x_1694_, lean_object* v_a_1695_, lean_object* v_a_1696_){
_start:
{
lean_object* v___x_1697_; uint8_t v___x_1698_; 
v___x_1697_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__1));
v___x_1698_ = l_Lean_Syntax_isOfKind(v_x_1694_, v___x_1697_);
if (v___x_1698_ == 0)
{
lean_object* v___x_1699_; lean_object* v___x_1700_; 
v___x_1699_ = lean_box(1);
v___x_1700_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1700_, 0, v___x_1699_);
lean_ctor_set(v___x_1700_, 1, v_a_1696_);
return v___x_1700_;
}
else
{
lean_object* v_quotContext_1701_; lean_object* v_currMacroScope_1702_; lean_object* v_ref_1703_; uint8_t v___x_1704_; lean_object* v___x_1705_; lean_object* v___x_1706_; lean_object* v___x_1707_; lean_object* v___x_1708_; lean_object* v___x_1709_; lean_object* v___x_1710_; lean_object* v___x_1711_; lean_object* v___x_1712_; lean_object* v___x_1713_; lean_object* v___x_1714_; lean_object* v___x_1715_; lean_object* v___x_1716_; lean_object* v___x_1717_; lean_object* v___x_1718_; lean_object* v___x_1719_; lean_object* v___x_1720_; lean_object* v___x_1721_; lean_object* v___x_1722_; lean_object* v___x_1723_; lean_object* v___x_1724_; lean_object* v___x_1725_; lean_object* v___x_1726_; lean_object* v___x_1727_; lean_object* v___x_1728_; lean_object* v___x_1729_; lean_object* v___x_1730_; lean_object* v___x_1731_; lean_object* v___x_1732_; lean_object* v___x_1733_; lean_object* v___x_1734_; lean_object* v___x_1735_; lean_object* v___x_1736_; lean_object* v___x_1737_; lean_object* v___x_1738_; lean_object* v___x_1739_; lean_object* v___x_1740_; lean_object* v___x_1741_; lean_object* v___x_1742_; lean_object* v___x_1743_; lean_object* v___x_1744_; lean_object* v___x_1745_; lean_object* v___x_1746_; lean_object* v___x_1747_; lean_object* v___x_1748_; lean_object* v___x_1749_; lean_object* v___x_1750_; lean_object* v___x_1751_; lean_object* v___x_1752_; lean_object* v___x_1753_; lean_object* v___x_1754_; lean_object* v___x_1755_; lean_object* v___x_1756_; lean_object* v___x_1757_; lean_object* v___x_1758_; lean_object* v___x_1759_; lean_object* v___x_1760_; lean_object* v___x_1761_; lean_object* v___x_1762_; lean_object* v___x_1763_; lean_object* v___x_1764_; lean_object* v___x_1765_; lean_object* v___x_1766_; lean_object* v___x_1767_; lean_object* v___x_1768_; lean_object* v___x_1769_; lean_object* v___x_1770_; lean_object* v___x_1771_; lean_object* v___x_1772_; lean_object* v___x_1773_; lean_object* v___x_1774_; lean_object* v___x_1775_; lean_object* v___x_1776_; lean_object* v___x_1777_; 
v_quotContext_1701_ = lean_ctor_get(v_a_1695_, 1);
v_currMacroScope_1702_ = lean_ctor_get(v_a_1695_, 2);
v_ref_1703_ = lean_ctor_get(v_a_1695_, 5);
v___x_1704_ = 0;
v___x_1705_ = l_Lean_SourceInfo_fromRef(v_ref_1703_, v___x_1704_);
v___x_1706_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
v___x_1707_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__1);
v___x_1708_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__2));
lean_inc_n(v_currMacroScope_1702_, 11);
lean_inc_n(v_quotContext_1701_, 11);
v___x_1709_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1708_, v_currMacroScope_1702_);
v___x_1710_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___closed__5));
lean_inc_n(v___x_1705_, 12);
v___x_1711_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1711_, 0, v___x_1705_);
lean_ctor_set(v___x_1711_, 1, v___x_1707_);
lean_ctor_set(v___x_1711_, 2, v___x_1709_);
lean_ctor_set(v___x_1711_, 3, v___x_1710_);
v___x_1712_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__12));
v___x_1713_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__14);
v___x_1714_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_1715_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1714_, v_currMacroScope_1702_);
v___x_1716_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__31));
v___x_1717_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1717_, 0, v___x_1705_);
lean_ctor_set(v___x_1717_, 1, v___x_1713_);
lean_ctor_set(v___x_1717_, 2, v___x_1715_);
lean_ctor_set(v___x_1717_, 3, v___x_1716_);
v___x_1718_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__33);
v___x_1719_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_1720_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1719_, v_currMacroScope_1702_);
v___x_1721_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__47));
v___x_1722_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1722_, 0, v___x_1705_);
lean_ctor_set(v___x_1722_, 1, v___x_1718_);
lean_ctor_set(v___x_1722_, 2, v___x_1720_);
lean_ctor_set(v___x_1722_, 3, v___x_1721_);
v___x_1723_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__49);
v___x_1724_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_1725_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1724_, v_currMacroScope_1702_);
v___x_1726_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__63));
v___x_1727_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1727_, 0, v___x_1705_);
lean_ctor_set(v___x_1727_, 1, v___x_1723_);
lean_ctor_set(v___x_1727_, 2, v___x_1725_);
lean_ctor_set(v___x_1727_, 3, v___x_1726_);
v___x_1728_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__108);
v___x_1729_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109));
v___x_1730_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1729_, v_currMacroScope_1702_);
v___x_1731_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__122));
v___x_1732_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1732_, 0, v___x_1705_);
lean_ctor_set(v___x_1732_, 1, v___x_1728_);
lean_ctor_set(v___x_1732_, 2, v___x_1730_);
lean_ctor_set(v___x_1732_, 3, v___x_1731_);
v___x_1733_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__124);
v___x_1734_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125));
v___x_1735_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1734_, v_currMacroScope_1702_);
v___x_1736_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__138));
v___x_1737_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1737_, 0, v___x_1705_);
lean_ctor_set(v___x_1737_, 1, v___x_1733_);
lean_ctor_set(v___x_1737_, 2, v___x_1735_);
lean_ctor_set(v___x_1737_, 3, v___x_1736_);
v___x_1738_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__140);
v___x_1739_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141));
v___x_1740_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1739_, v_currMacroScope_1702_);
v___x_1741_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__154));
v___x_1742_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1742_, 0, v___x_1705_);
lean_ctor_set(v___x_1742_, 1, v___x_1738_);
lean_ctor_set(v___x_1742_, 2, v___x_1740_);
lean_ctor_set(v___x_1742_, 3, v___x_1741_);
v___x_1743_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__156);
v___x_1744_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157));
v___x_1745_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1744_, v_currMacroScope_1702_);
v___x_1746_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__170));
v___x_1747_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1747_, 0, v___x_1705_);
lean_ctor_set(v___x_1747_, 1, v___x_1743_);
lean_ctor_set(v___x_1747_, 2, v___x_1745_);
lean_ctor_set(v___x_1747_, 3, v___x_1746_);
v___x_1748_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__172);
v___x_1749_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173));
v___x_1750_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1749_, v_currMacroScope_1702_);
v___x_1751_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__186));
v___x_1752_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1752_, 0, v___x_1705_);
lean_ctor_set(v___x_1752_, 1, v___x_1748_);
lean_ctor_set(v___x_1752_, 2, v___x_1750_);
lean_ctor_set(v___x_1752_, 3, v___x_1751_);
v___x_1753_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__188);
v___x_1754_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__189));
v___x_1755_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1754_, v_currMacroScope_1702_);
v___x_1756_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__202));
v___x_1757_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1757_, 0, v___x_1705_);
lean_ctor_set(v___x_1757_, 1, v___x_1753_);
lean_ctor_set(v___x_1757_, 2, v___x_1755_);
lean_ctor_set(v___x_1757_, 3, v___x_1756_);
v___x_1758_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__91);
v___x_1759_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_1760_ = l_Lean_addMacroScope(v_quotContext_1701_, v___x_1759_, v_currMacroScope_1702_);
v___x_1761_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__105));
v___x_1762_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1762_, 0, v___x_1705_);
lean_ctor_set(v___x_1762_, 1, v___x_1758_);
lean_ctor_set(v___x_1762_, 2, v___x_1760_);
lean_ctor_set(v___x_1762_, 3, v___x_1761_);
v___x_1763_ = lean_unsigned_to_nat(10u);
v___x_1764_ = lean_mk_empty_array_with_capacity(v___x_1763_);
v___x_1765_ = lean_array_push(v___x_1764_, v___x_1717_);
v___x_1766_ = lean_array_push(v___x_1765_, v___x_1722_);
v___x_1767_ = lean_array_push(v___x_1766_, v___x_1727_);
v___x_1768_ = lean_array_push(v___x_1767_, v___x_1732_);
v___x_1769_ = lean_array_push(v___x_1768_, v___x_1737_);
v___x_1770_ = lean_array_push(v___x_1769_, v___x_1742_);
v___x_1771_ = lean_array_push(v___x_1770_, v___x_1747_);
v___x_1772_ = lean_array_push(v___x_1771_, v___x_1752_);
v___x_1773_ = lean_array_push(v___x_1772_, v___x_1757_);
v___x_1774_ = lean_array_push(v___x_1773_, v___x_1762_);
v___x_1775_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1775_, 0, v___x_1705_);
lean_ctor_set(v___x_1775_, 1, v___x_1712_);
lean_ctor_set(v___x_1775_, 2, v___x_1774_);
v___x_1776_ = l_Lean_Syntax_node2(v___x_1705_, v___x_1706_, v___x_1711_, v___x_1775_);
v___x_1777_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1777_, 0, v___x_1776_);
lean_ctor_set(v___x_1777_, 1, v_a_1696_);
return v___x_1777_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1___boxed(lean_object* v_x_1778_, lean_object* v_a_1779_, lean_object* v_a_1780_){
_start:
{
lean_object* v_res_1781_; 
v_res_1781_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termST__1(v_x_1778_, v_a_1779_, v_a_1780_);
lean_dec_ref(v_a_1779_);
return v_res_1781_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muState__1(lean_object* v_x_1782_, lean_object* v_a_1783_, lean_object* v_a_1784_){
_start:
{
lean_object* v___x_1785_; uint8_t v___x_1786_; 
v___x_1785_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__4));
lean_inc(v_x_1782_);
v___x_1786_ = l_Lean_Syntax_isOfKind(v_x_1782_, v___x_1785_);
if (v___x_1786_ == 0)
{
lean_object* v___x_1787_; lean_object* v___x_1788_; 
lean_dec(v_x_1782_);
v___x_1787_ = lean_box(0);
v___x_1788_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1788_, 0, v___x_1787_);
lean_ctor_set(v___x_1788_, 1, v_a_1784_);
return v___x_1788_;
}
else
{
lean_object* v___x_1789_; lean_object* v___x_1790_; lean_object* v___x_1791_; uint8_t v___x_1792_; 
v___x_1789_ = lean_unsigned_to_nat(0u);
v___x_1790_ = l_Lean_Syntax_getArg(v_x_1782_, v___x_1789_);
v___x_1791_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muRw__1___closed__1));
lean_inc(v___x_1790_);
v___x_1792_ = l_Lean_Syntax_isOfKind(v___x_1790_, v___x_1791_);
if (v___x_1792_ == 0)
{
lean_object* v___x_1793_; lean_object* v___x_1794_; 
lean_dec(v___x_1790_);
lean_dec(v_x_1782_);
v___x_1793_ = lean_box(0);
v___x_1794_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1794_, 0, v___x_1793_);
lean_ctor_set(v___x_1794_, 1, v_a_1784_);
return v___x_1794_;
}
else
{
lean_object* v___x_1795_; lean_object* v___x_1796_; lean_object* v___x_1797_; uint8_t v___x_1798_; 
v___x_1795_ = lean_unsigned_to_nat(1u);
v___x_1796_ = l_Lean_Syntax_getArg(v_x_1782_, v___x_1795_);
lean_dec(v_x_1782_);
v___x_1797_ = lean_unsigned_to_nat(10u);
lean_inc(v___x_1796_);
v___x_1798_ = l_Lean_Syntax_matchesNull(v___x_1796_, v___x_1797_);
if (v___x_1798_ == 0)
{
lean_object* v___x_1799_; lean_object* v___x_1800_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1799_ = lean_box(0);
v___x_1800_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1800_, 0, v___x_1799_);
lean_ctor_set(v___x_1800_, 1, v_a_1784_);
return v___x_1800_;
}
else
{
lean_object* v___x_1801_; lean_object* v___x_1802_; uint8_t v___x_1803_; 
v___x_1801_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1789_);
v___x_1802_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__15));
v___x_1803_ = l_Lean_Syntax_matchesIdent(v___x_1801_, v___x_1802_);
lean_dec(v___x_1801_);
if (v___x_1803_ == 0)
{
lean_object* v___x_1804_; lean_object* v___x_1805_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1804_ = lean_box(0);
v___x_1805_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1805_, 0, v___x_1804_);
lean_ctor_set(v___x_1805_, 1, v_a_1784_);
return v___x_1805_;
}
else
{
lean_object* v___x_1806_; lean_object* v___x_1807_; uint8_t v___x_1808_; 
v___x_1806_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1795_);
v___x_1807_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__34));
v___x_1808_ = l_Lean_Syntax_matchesIdent(v___x_1806_, v___x_1807_);
lean_dec(v___x_1806_);
if (v___x_1808_ == 0)
{
lean_object* v___x_1809_; lean_object* v___x_1810_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1809_ = lean_box(0);
v___x_1810_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1810_, 0, v___x_1809_);
lean_ctor_set(v___x_1810_, 1, v_a_1784_);
return v___x_1810_;
}
else
{
lean_object* v___x_1811_; lean_object* v___x_1812_; lean_object* v___x_1813_; uint8_t v___x_1814_; 
v___x_1811_ = lean_unsigned_to_nat(2u);
v___x_1812_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1811_);
v___x_1813_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__50));
v___x_1814_ = l_Lean_Syntax_matchesIdent(v___x_1812_, v___x_1813_);
lean_dec(v___x_1812_);
if (v___x_1814_ == 0)
{
lean_object* v___x_1815_; lean_object* v___x_1816_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1815_ = lean_box(0);
v___x_1816_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1816_, 0, v___x_1815_);
lean_ctor_set(v___x_1816_, 1, v_a_1784_);
return v___x_1816_;
}
else
{
lean_object* v___x_1817_; lean_object* v___x_1818_; lean_object* v___x_1819_; uint8_t v___x_1820_; 
v___x_1817_ = lean_unsigned_to_nat(3u);
v___x_1818_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1817_);
v___x_1819_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__109));
v___x_1820_ = l_Lean_Syntax_matchesIdent(v___x_1818_, v___x_1819_);
lean_dec(v___x_1818_);
if (v___x_1820_ == 0)
{
lean_object* v___x_1821_; lean_object* v___x_1822_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1821_ = lean_box(0);
v___x_1822_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1822_, 0, v___x_1821_);
lean_ctor_set(v___x_1822_, 1, v_a_1784_);
return v___x_1822_;
}
else
{
lean_object* v___x_1823_; lean_object* v___x_1824_; lean_object* v___x_1825_; uint8_t v___x_1826_; 
v___x_1823_ = lean_unsigned_to_nat(4u);
v___x_1824_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1823_);
v___x_1825_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__125));
v___x_1826_ = l_Lean_Syntax_matchesIdent(v___x_1824_, v___x_1825_);
lean_dec(v___x_1824_);
if (v___x_1826_ == 0)
{
lean_object* v___x_1827_; lean_object* v___x_1828_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1827_ = lean_box(0);
v___x_1828_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1828_, 0, v___x_1827_);
lean_ctor_set(v___x_1828_, 1, v_a_1784_);
return v___x_1828_;
}
else
{
lean_object* v___x_1829_; lean_object* v___x_1830_; lean_object* v___x_1831_; uint8_t v___x_1832_; 
v___x_1829_ = lean_unsigned_to_nat(5u);
v___x_1830_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1829_);
v___x_1831_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__141));
v___x_1832_ = l_Lean_Syntax_matchesIdent(v___x_1830_, v___x_1831_);
lean_dec(v___x_1830_);
if (v___x_1832_ == 0)
{
lean_object* v___x_1833_; lean_object* v___x_1834_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1833_ = lean_box(0);
v___x_1834_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1834_, 0, v___x_1833_);
lean_ctor_set(v___x_1834_, 1, v_a_1784_);
return v___x_1834_;
}
else
{
lean_object* v___x_1835_; lean_object* v___x_1836_; lean_object* v___x_1837_; uint8_t v___x_1838_; 
v___x_1835_ = lean_unsigned_to_nat(6u);
v___x_1836_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1835_);
v___x_1837_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__157));
v___x_1838_ = l_Lean_Syntax_matchesIdent(v___x_1836_, v___x_1837_);
lean_dec(v___x_1836_);
if (v___x_1838_ == 0)
{
lean_object* v___x_1839_; lean_object* v___x_1840_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1839_ = lean_box(0);
v___x_1840_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1840_, 0, v___x_1839_);
lean_ctor_set(v___x_1840_, 1, v_a_1784_);
return v___x_1840_;
}
else
{
lean_object* v___x_1841_; lean_object* v___x_1842_; lean_object* v___x_1843_; uint8_t v___x_1844_; 
v___x_1841_ = lean_unsigned_to_nat(7u);
v___x_1842_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1841_);
v___x_1843_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__173));
v___x_1844_ = l_Lean_Syntax_matchesIdent(v___x_1842_, v___x_1843_);
lean_dec(v___x_1842_);
if (v___x_1844_ == 0)
{
lean_object* v___x_1845_; lean_object* v___x_1846_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1845_ = lean_box(0);
v___x_1846_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1846_, 0, v___x_1845_);
lean_ctor_set(v___x_1846_, 1, v_a_1784_);
return v___x_1846_;
}
else
{
lean_object* v___x_1847_; lean_object* v___x_1848_; lean_object* v___x_1849_; uint8_t v___x_1850_; 
v___x_1847_ = lean_unsigned_to_nat(8u);
v___x_1848_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1847_);
v___x_1849_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__189));
v___x_1850_ = l_Lean_Syntax_matchesIdent(v___x_1848_, v___x_1849_);
lean_dec(v___x_1848_);
if (v___x_1850_ == 0)
{
lean_object* v___x_1851_; lean_object* v___x_1852_; 
lean_dec(v___x_1796_);
lean_dec(v___x_1790_);
v___x_1851_ = lean_box(0);
v___x_1852_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1852_, 0, v___x_1851_);
lean_ctor_set(v___x_1852_, 1, v_a_1784_);
return v___x_1852_;
}
else
{
lean_object* v___x_1853_; lean_object* v___x_1854_; lean_object* v___x_1855_; uint8_t v___x_1856_; 
v___x_1853_ = lean_unsigned_to_nat(9u);
v___x_1854_ = l_Lean_Syntax_getArg(v___x_1796_, v___x_1853_);
lean_dec(v___x_1796_);
v___x_1855_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______macroRules____private__TensorEngine__Proofs__Programs__Muon__Exec__0__TensorEngine__Programs__GenX__Muon__termRW__1___closed__92));
v___x_1856_ = l_Lean_Syntax_matchesIdent(v___x_1854_, v___x_1855_);
lean_dec(v___x_1854_);
if (v___x_1856_ == 0)
{
lean_object* v___x_1857_; lean_object* v___x_1858_; 
lean_dec(v___x_1790_);
v___x_1857_ = lean_box(0);
v___x_1858_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1858_, 0, v___x_1857_);
lean_ctor_set(v___x_1858_, 1, v_a_1784_);
return v___x_1858_;
}
else
{
lean_object* v_ref_1859_; uint8_t v___x_1860_; lean_object* v___x_1861_; lean_object* v___x_1862_; lean_object* v___x_1863_; lean_object* v___x_1864_; lean_object* v___x_1865_; lean_object* v___x_1866_; 
v_ref_1859_ = l_Lean_replaceRef(v___x_1790_, v_a_1783_);
lean_dec(v___x_1790_);
v___x_1860_ = 0;
v___x_1861_ = l_Lean_SourceInfo_fromRef(v_ref_1859_, v___x_1860_);
lean_dec(v_ref_1859_);
v___x_1862_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__1));
v___x_1863_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_termST___closed__2));
lean_inc(v___x_1861_);
v___x_1864_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1864_, 0, v___x_1861_);
lean_ctor_set(v___x_1864_, 1, v___x_1863_);
v___x_1865_ = l_Lean_Syntax_node1(v___x_1861_, v___x_1862_, v___x_1864_);
v___x_1866_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1866_, 0, v___x_1865_);
lean_ctor_set(v___x_1866_, 1, v_a_1784_);
return v___x_1866_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muState__1___boxed(lean_object* v_x_1867_, lean_object* v_a_1868_, lean_object* v_a_1869_){
_start:
{
lean_object* v_res_1870_; 
v_res_1870_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon___aux__TensorEngine__Proofs__Programs__Muon__Exec______unexpand__TensorEngine__Programs__GenX__Muon__muState__1(v_x_1867_, v_a_1868_, v_a_1869_);
lean_dec(v_a_1868_);
return v_res_1870_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter___redArg(lean_object* v_x_1871_, lean_object* v_h__1_1872_, lean_object* v_h__2_1873_){
_start:
{
lean_object* v_zero_1874_; uint8_t v_isZero_1875_; 
v_zero_1874_ = lean_unsigned_to_nat(0u);
v_isZero_1875_ = lean_nat_dec_eq(v_x_1871_, v_zero_1874_);
if (v_isZero_1875_ == 1)
{
lean_object* v___x_1876_; lean_object* v___x_1877_; 
lean_dec(v_h__2_1873_);
v___x_1876_ = lean_box(0);
v___x_1877_ = lean_apply_1(v_h__1_1872_, v___x_1876_);
return v___x_1877_;
}
else
{
lean_object* v_one_1878_; lean_object* v_n_1879_; lean_object* v___x_1880_; 
lean_dec(v_h__1_1872_);
v_one_1878_ = lean_unsigned_to_nat(1u);
v_n_1879_ = lean_nat_sub(v_x_1871_, v_one_1878_);
v___x_1880_ = lean_apply_1(v_h__2_1873_, v_n_1879_);
return v___x_1880_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter___redArg___boxed(lean_object* v_x_1881_, lean_object* v_h__1_1882_, lean_object* v_h__2_1883_){
_start:
{
lean_object* v_res_1884_; 
v_res_1884_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter___redArg(v_x_1881_, v_h__1_1882_, v_h__2_1883_);
lean_dec(v_x_1881_);
return v_res_1884_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter(lean_object* v_motive_1885_, lean_object* v_x_1886_, lean_object* v_h__1_1887_, lean_object* v_h__2_1888_){
_start:
{
lean_object* v_zero_1889_; uint8_t v_isZero_1890_; 
v_zero_1889_ = lean_unsigned_to_nat(0u);
v_isZero_1890_ = lean_nat_dec_eq(v_x_1886_, v_zero_1889_);
if (v_isZero_1890_ == 1)
{
lean_object* v___x_1891_; lean_object* v___x_1892_; 
lean_dec(v_h__2_1888_);
v___x_1891_ = lean_box(0);
v___x_1892_ = lean_apply_1(v_h__1_1887_, v___x_1891_);
return v___x_1892_;
}
else
{
lean_object* v_one_1893_; lean_object* v_n_1894_; lean_object* v___x_1895_; 
lean_dec(v_h__1_1887_);
v_one_1893_ = lean_unsigned_to_nat(1u);
v_n_1894_ = lean_nat_sub(v_x_1886_, v_one_1893_);
v___x_1895_ = lean_apply_1(v_h__2_1888_, v_n_1894_);
return v___x_1895_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter___boxed(lean_object* v_motive_1896_, lean_object* v_x_1897_, lean_object* v_h__1_1898_, lean_object* v_h__2_1899_){
_start:
{
lean_object* v_res_1900_; 
v_res_1900_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Muon_Exec_0__TensorEngine_Programs_GenX_Muon_h1M_match__1_splitter(v_motive_1896_, v_x_1897_, v_h__1_1898_, v_h__2_1899_);
lean_dec(v_x_1897_);
return v_res_1900_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Muon_Rows(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Muon_Exec(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Analysis_Real_Sqrt(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Muon_Rows(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
