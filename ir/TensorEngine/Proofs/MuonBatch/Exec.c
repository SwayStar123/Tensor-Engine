// Lean compiler output
// Module: TensorEngine.Proofs.MuonBatch.Exec
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.Proofs.MuonBatch.Cols public import TensorEngine.Proofs.MuonBatch.Net public import TensorEngine.Proofs.MuonBatch.RowsProg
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
lean_object* l_Lean_Name_mkStr5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_str___override(lean_object*, lean_object*);
lean_object* l_Lean_Name_num___override(lean_object*, lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesNull(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesIdent(lean_object*, lean_object*);
lean_object* l_Lean_replaceRef(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "MuonBatch"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(21, 186, 7, 129, 6, 168, 191, 193)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Exec"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(144, 159, 180, 228, 206, 210, 214, 242)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(233, 61, 141, 223, 107, 253, 118, 104)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__10_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(234, 115, 255, 63, 239, 146, 96, 103)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value),LEAN_SCALAR_PTR_LITERAL(109, 38, 163, 215, 250, 50, 104, 239)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__13_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "GenX"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value),LEAN_SCALAR_PTR_LITERAL(166, 204, 53, 116, 99, 92, 98, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(132, 140, 204, 28, 9, 166, 167, 26)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termRW"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__17_value),LEAN_SCALAR_PTR_LITERAL(160, 97, 170, 218, 152, 1, 107, 1)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__18_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "RW"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__19_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__18_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__20_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__21_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__21_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "muRw"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__5_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__6;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(98, 182, 61, 56, 130, 207, 229, 64)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(246, 194, 129, 61, 33, 192, 111, 158)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(99, 168, 14, 74, 28, 68, 171, 6)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "C"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__13_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(118, 87, 66, 208, 34, 24, 101, 135)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(118, 87, 66, 208, 34, 24, 101, 135)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "_@"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(71, 23, 218, 207, 32, 27, 218, 4)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(220, 221, 209, 29, 246, 183, 119, 103)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__19_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(51, 180, 159, 239, 103, 85, 74, 133)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__20_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(245, 152, 167, 224, 128, 173, 235, 34)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__21_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(112, 1, 146, 188, 73, 246, 162, 112)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__22_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__23;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "_hygCtx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__25_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__25;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "_hyg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__27;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__28_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__28;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__29_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__29;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "μ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__31_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__31_value),LEAN_SCALAR_PTR_LITERAL(149, 153, 119, 237, 51, 120, 116, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__31_value),LEAN_SCALAR_PTR_LITERAL(149, 153, 119, 237, 51, 120, 116, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__34_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(40, 39, 60, 161, 180, 210, 59, 252)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__35_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(191, 255, 230, 203, 21, 76, 76, 155)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__36_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(20, 244, 219, 244, 44, 70, 64, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__37_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(62, 182, 178, 11, 158, 234, 250, 66)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__38_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__38_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(151, 223, 20, 35, 35, 61, 35, 178)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__39_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__40;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__41_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__41;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__42_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__42;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__43_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__43;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__44_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__44;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ks"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__46_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(131, 160, 134, 125, 245, 22, 178, 187)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(131, 160, 134, 125, 245, 22, 178, 187)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__49 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__49_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(246, 198, 208, 132, 156, 103, 85, 202)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__50_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__50_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(161, 243, 188, 159, 200, 132, 33, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__51_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__51_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(226, 90, 206, 253, 190, 26, 226, 237)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__52 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__52_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__52_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(240, 206, 217, 252, 4, 46, 91, 66)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__53_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(89, 131, 93, 210, 188, 230, 254, 165)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__54_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__55_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__55;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__56_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__56;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__57_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__57;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__58_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__58;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__59_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__59;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__61 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__61_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__63_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__63_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__65 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__65_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__66 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__66_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__66_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__67 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__67_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__68 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__68_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(246, 194, 129, 61, 33, 192, 111, 158)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__70_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__71 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__71_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Matrix"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__72 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__72_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__72_value),LEAN_SCALAR_PTR_LITERAL(214, 58, 148, 51, 223, 251, 16, 41)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__73 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__73_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__73_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__74 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__74_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Finset"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__75 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__75_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__75_value),LEAN_SCALAR_PTR_LITERAL(87, 75, 221, 45, 221, 79, 84, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__76 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__76_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__76_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__77 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__77_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__77_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__78 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__74_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__78_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__79 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__79_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__71_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__79_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__80 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__80_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "nzExec"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__81 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__81_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__81_value),LEAN_SCALAR_PTR_LITERAL(195, 227, 19, 154, 149, 143, 228, 122)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Muon"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__84 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__84_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__84_value),LEAN_SCALAR_PTR_LITERAL(0, 101, 24, 148, 149, 100, 205, 106)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__81_value),LEAN_SCALAR_PTR_LITERAL(60, 18, 1, 234, 125, 183, 214, 22)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__85_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__86 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__86_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__86_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__87 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__87_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 2, .m_data = "ε0"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__88 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__88_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__88_value),LEAN_SCALAR_PTR_LITERAL(30, 15, 3, 55, 161, 41, 99, 154)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__91_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__88_value),LEAN_SCALAR_PTR_LITERAL(30, 15, 3, 55, 161, 41, 99, 154)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__91 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__91_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__92_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__91_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(191, 122, 103, 72, 138, 194, 36, 38)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__92 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__92_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__93_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__92_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(36, 124, 7, 19, 168, 135, 58, 15)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__93 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__93_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__94_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__93_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(75, 183, 54, 116, 10, 41, 215, 82)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__94 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__94_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__95_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__94_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(13, 124, 228, 219, 239, 71, 123, 34)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__95 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__95_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__96_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__95_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(232, 104, 237, 253, 128, 149, 128, 184)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__96 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__96_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__97_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__97;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__98_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__98;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__99_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__99;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__100_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__100;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__101_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__101;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__103_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__103 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__103_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__104_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "act"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__104 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__104_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__104_value),LEAN_SCALAR_PTR_LITERAL(124, 78, 98, 246, 138, 195, 132, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__107_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__104_value),LEAN_SCALAR_PTR_LITERAL(124, 78, 98, 246, 138, 195, 132, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__107 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__107_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__108_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__107_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(117, 148, 74, 90, 234, 131, 169, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__108 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__108_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__109_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__108_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(182, 216, 52, 31, 135, 50, 234, 216)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__109 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__109_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__110_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__109_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(81, 161, 148, 179, 210, 48, 146, 13)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__110 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__110_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__111_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__110_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(63, 67, 202, 87, 46, 162, 240, 40)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__111 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__111_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__112_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__111_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(2, 69, 177, 119, 230, 109, 90, 129)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__112 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__112_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__113_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__113;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__114_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__114;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__115_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__115;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__116_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__116;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__117_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__117;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__119_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "dact"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__119 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__119_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__119_value),LEAN_SCALAR_PTR_LITERAL(191, 220, 109, 17, 224, 235, 183, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__122_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__119_value),LEAN_SCALAR_PTR_LITERAL(191, 220, 109, 17, 224, 235, 183, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__122 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__122_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__123_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__122_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(74, 137, 230, 183, 144, 206, 65, 93)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__123 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__123_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__124_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__123_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(117, 206, 247, 83, 204, 166, 7, 126)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__124 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__124_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__125_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__124_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(38, 41, 11, 6, 151, 177, 144, 108)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__125 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__125_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__126_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__125_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(4, 54, 108, 241, 145, 80, 184, 85)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__126 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__126_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__127_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__126_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(213, 115, 77, 137, 232, 53, 253, 50)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__127 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__127_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__128_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__128;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__129_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__129;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__130_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__130;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__131_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__131;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__132_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__132;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__134_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "dl"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__134 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__134_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__134_value),LEAN_SCALAR_PTR_LITERAL(51, 69, 94, 51, 60, 38, 191, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__137_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__134_value),LEAN_SCALAR_PTR_LITERAL(51, 69, 94, 51, 60, 38, 191, 139)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__137 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__137_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__138_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__137_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(198, 244, 12, 141, 254, 92, 7, 88)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__138 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__138_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__139_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__138_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(241, 178, 133, 170, 206, 162, 209, 27)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__139 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__139_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__140_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__139_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(82, 49, 55, 253, 195, 140, 14, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__140 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__140_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__141_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__140_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(128, 86, 216, 102, 182, 254, 171, 252)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__141 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__141_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__142_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__141_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(169, 68, 147, 21, 28, 73, 11, 9)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__142 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__142_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__143_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__143;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__144_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__144;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__145_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__145;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__146_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__146;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__147_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__147;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__149_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "η"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__149 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__149_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__149_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__152_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__149_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__152 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__152_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__153_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__152_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(192, 17, 190, 173, 88, 190, 17, 35)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__153 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__153_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__154_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__153_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(199, 64, 135, 92, 12, 140, 110, 247)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__154 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__154_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__155_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__154_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(108, 150, 5, 87, 17, 16, 170, 67)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__155 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__155_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__156_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__155_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(150, 115, 72, 249, 206, 224, 40, 1)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__156 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__156_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__157_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__156_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(207, 41, 104, 97, 189, 253, 155, 143)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__157 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__157_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__158_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__158;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__159_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__159;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__160_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__160;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__161_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__161;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__162_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__162;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__164_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "lam"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__164 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__164_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__164_value),LEAN_SCALAR_PTR_LITERAL(127, 151, 111, 115, 93, 99, 227, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__167_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__164_value),LEAN_SCALAR_PTR_LITERAL(127, 151, 111, 115, 93, 99, 227, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__167 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__167_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__168_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__167_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(10, 161, 49, 40, 160, 77, 154, 177)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__168 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__168_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__169_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__168_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(53, 97, 232, 116, 49, 255, 228, 181)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__169 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__169_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__170_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__169_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(102, 67, 207, 155, 208, 111, 35, 80)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__170 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__170_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__171_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__170_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(196, 2, 75, 0, 215, 17, 79, 80)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__171 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__171_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__172_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__171_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(21, 125, 168, 111, 237, 239, 213, 67)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__172 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__172_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__173_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__173;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__174_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__174;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__175_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__175;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__176_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__176;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__177_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__177;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__179_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Ws"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__179 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__179_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__181_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__179_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__181 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__181_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__182_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__179_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__182 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__182_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__183_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__182_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(42, 162, 67, 86, 101, 208, 39, 109)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__183 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__183_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__184_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__183_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(149, 195, 174, 153, 170, 178, 181, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__184 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__184_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__185_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__184_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__4_value),LEAN_SCALAR_PTR_LITERAL(134, 74, 193, 79, 195, 154, 222, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__185 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__185_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__186_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__185_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(228, 87, 2, 88, 218, 203, 124, 204)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__186 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__186_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__187_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__186_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__8_value),LEAN_SCALAR_PTR_LITERAL(181, 214, 134, 173, 147, 236, 250, 50)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__187 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__187_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__188_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__188;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__189_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__189;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__190_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__190;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__191_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__191;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__192_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__192;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termMO"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__0_value),LEAN_SCALAR_PTR_LITERAL(136, 38, 66, 29, 126, 65, 192, 9)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "MO"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "muMo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(241, 208, 7, 8, 65, 170, 18, 252)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(246, 194, 129, 61, 33, 192, 111, 158)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(32, 35, 70, 84, 125, 162, 5, 104)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muMo__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muMo__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termXX__"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__0_value),LEAN_SCALAR_PTR_LITERAL(230, 183, 101, 195, 110, 72, 42, 217)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "andthen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__2_value),LEAN_SCALAR_PTR_LITERAL(40, 255, 78, 30, 143, 119, 117, 174)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "XX "};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__4_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__6_value),LEAN_SCALAR_PTR_LITERAL(187, 230, 181, 162, 253, 146, 122, 119)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 7}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__7_value),((lean_object*)(((size_t)(1024) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__9_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__1_value),((lean_object*)(((size_t)(1022) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__10_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__11_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX____ = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "h1B"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(67, 37, 0, 17, 11, 191, 61, 146)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(246, 194, 129, 61, 33, 192, 111, 158)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(194, 232, 153, 106, 221, 163, 203, 3)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__4_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__6_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__7_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termDD__"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__0_value),LEAN_SCALAR_PTR_LITERAL(75, 252, 94, 0, 128, 198, 73, 23)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "DD "};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__4_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__8_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__1_value),((lean_object*)(((size_t)(1022) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__5_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__6_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD____ = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__6_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "d2B"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(20, 245, 12, 194, 247, 51, 163, 29)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(246, 194, 129, 61, 33, 192, 111, 158)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(189, 179, 13, 70, 132, 230, 160, 223)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__d2B__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__d2B__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termCC"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__0_value),LEAN_SCALAR_PTR_LITERAL(127, 233, 19, 177, 63, 97, 182, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "CC"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "coreB"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(252, 87, 110, 248, 205, 77, 30, 180)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(246, 194, 129, 61, 33, 192, 111, 158)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(213, 199, 57, 254, 12, 198, 186, 196)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__coreB__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__coreB__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termST"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__0_value),LEAN_SCALAR_PTR_LITERAL(192, 148, 37, 57, 102, 229, 238, 67)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ST"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "muState"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(179, 81, 112, 189, 154, 8, 203, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__14_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__6_value),LEAN_SCALAR_PTR_LITERAL(246, 194, 129, 61, 33, 192, 111, 158)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(178, 95, 117, 224, 182, 19, 159, 249)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__4_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__6_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__7_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muState__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muState__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__6(void){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; 
v___x_60_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__5));
v___x_61_ = l_String_toRawSubstring_x27(v___x_60_);
return v___x_61_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14(void){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_80_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__13));
v___x_81_ = l_String_toRawSubstring_x27(v___x_80_);
return v___x_81_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__23(void){
_start:
{
lean_object* v___x_103_; lean_object* v___x_104_; lean_object* v___x_105_; 
v___x_103_ = lean_unsigned_to_nat(2480054284u);
v___x_104_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__22));
v___x_105_ = l_Lean_Name_num___override(v___x_104_, v___x_103_);
return v___x_105_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__25(void){
_start:
{
lean_object* v___x_107_; lean_object* v___x_108_; lean_object* v___x_109_; 
v___x_107_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_108_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__23, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__23_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__23);
v___x_109_ = l_Lean_Name_str___override(v___x_108_, v___x_107_);
return v___x_109_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__27(void){
_start:
{
lean_object* v___x_111_; lean_object* v___x_112_; lean_object* v___x_113_; 
v___x_111_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_112_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__25, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__25_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__25);
v___x_113_ = l_Lean_Name_str___override(v___x_112_, v___x_111_);
return v___x_113_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__28(void){
_start:
{
lean_object* v___x_114_; lean_object* v___x_115_; lean_object* v___x_116_; 
v___x_114_ = lean_unsigned_to_nat(60u);
v___x_115_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__27, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__27_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__27);
v___x_116_ = l_Lean_Name_num___override(v___x_115_, v___x_114_);
return v___x_116_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__29(void){
_start:
{
lean_object* v___x_117_; lean_object* v___x_118_; lean_object* v___x_119_; 
v___x_117_ = lean_box(0);
v___x_118_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__28, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__28_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__28);
v___x_119_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_119_, 0, v___x_118_);
lean_ctor_set(v___x_119_, 1, v___x_117_);
return v___x_119_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30(void){
_start:
{
lean_object* v___x_120_; lean_object* v___x_121_; lean_object* v___x_122_; 
v___x_120_ = lean_box(0);
v___x_121_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__29, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__29_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__29);
v___x_122_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_122_, 0, v___x_121_);
lean_ctor_set(v___x_122_, 1, v___x_120_);
return v___x_122_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32(void){
_start:
{
lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_124_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__31));
v___x_125_ = l_String_toRawSubstring_x27(v___x_124_);
return v___x_125_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__40(void){
_start:
{
lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; 
v___x_146_ = lean_unsigned_to_nat(2480054284u);
v___x_147_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__39));
v___x_148_ = l_Lean_Name_num___override(v___x_147_, v___x_146_);
return v___x_148_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__41(void){
_start:
{
lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; 
v___x_149_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_150_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__40, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__40_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__40);
v___x_151_ = l_Lean_Name_str___override(v___x_150_, v___x_149_);
return v___x_151_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__42(void){
_start:
{
lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; 
v___x_152_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_153_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__41, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__41_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__41);
v___x_154_ = l_Lean_Name_str___override(v___x_153_, v___x_152_);
return v___x_154_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__43(void){
_start:
{
lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; 
v___x_155_ = lean_unsigned_to_nat(61u);
v___x_156_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__42, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__42_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__42);
v___x_157_ = l_Lean_Name_num___override(v___x_156_, v___x_155_);
return v___x_157_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__44(void){
_start:
{
lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; 
v___x_158_ = lean_box(0);
v___x_159_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__43, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__43_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__43);
v___x_160_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_160_, 0, v___x_159_);
lean_ctor_set(v___x_160_, 1, v___x_158_);
return v___x_160_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45(void){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; 
v___x_161_ = lean_box(0);
v___x_162_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__44, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__44_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__44);
v___x_163_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_163_, 0, v___x_162_);
lean_ctor_set(v___x_163_, 1, v___x_161_);
return v___x_163_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47(void){
_start:
{
lean_object* v___x_165_; lean_object* v___x_166_; 
v___x_165_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__46));
v___x_166_ = l_String_toRawSubstring_x27(v___x_165_);
return v___x_166_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__55(void){
_start:
{
lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; 
v___x_187_ = lean_unsigned_to_nat(2480054284u);
v___x_188_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__54));
v___x_189_ = l_Lean_Name_num___override(v___x_188_, v___x_187_);
return v___x_189_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__56(void){
_start:
{
lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; 
v___x_190_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_191_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__55, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__55_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__55);
v___x_192_ = l_Lean_Name_str___override(v___x_191_, v___x_190_);
return v___x_192_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__57(void){
_start:
{
lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; 
v___x_193_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_194_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__56, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__56_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__56);
v___x_195_ = l_Lean_Name_str___override(v___x_194_, v___x_193_);
return v___x_195_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__58(void){
_start:
{
lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; 
v___x_196_ = lean_unsigned_to_nat(62u);
v___x_197_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__57, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__57_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__57);
v___x_198_ = l_Lean_Name_num___override(v___x_197_, v___x_196_);
return v___x_198_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__59(void){
_start:
{
lean_object* v___x_199_; lean_object* v___x_200_; lean_object* v___x_201_; 
v___x_199_ = lean_box(0);
v___x_200_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__58, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__58_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__58);
v___x_201_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_201_, 0, v___x_200_);
lean_ctor_set(v___x_201_, 1, v___x_199_);
return v___x_201_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60(void){
_start:
{
lean_object* v___x_202_; lean_object* v___x_203_; lean_object* v___x_204_; 
v___x_202_ = lean_box(0);
v___x_203_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__59, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__59_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__59);
v___x_204_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_204_, 0, v___x_203_);
lean_ctor_set(v___x_204_, 1, v___x_202_);
return v___x_204_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69(void){
_start:
{
lean_object* v___x_222_; lean_object* v___x_223_; 
v___x_222_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__68));
v___x_223_ = l_String_toRawSubstring_x27(v___x_222_);
return v___x_223_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82(void){
_start:
{
lean_object* v___x_251_; lean_object* v___x_252_; 
v___x_251_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__81));
v___x_252_ = l_String_toRawSubstring_x27(v___x_251_);
return v___x_252_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89(void){
_start:
{
lean_object* v___x_269_; lean_object* v___x_270_; 
v___x_269_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__88));
v___x_270_ = l_String_toRawSubstring_x27(v___x_269_);
return v___x_270_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__97(void){
_start:
{
lean_object* v___x_291_; lean_object* v___x_292_; lean_object* v___x_293_; 
v___x_291_ = lean_unsigned_to_nat(2480054284u);
v___x_292_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__96));
v___x_293_ = l_Lean_Name_num___override(v___x_292_, v___x_291_);
return v___x_293_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__98(void){
_start:
{
lean_object* v___x_294_; lean_object* v___x_295_; lean_object* v___x_296_; 
v___x_294_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_295_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__97, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__97_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__97);
v___x_296_ = l_Lean_Name_str___override(v___x_295_, v___x_294_);
return v___x_296_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__99(void){
_start:
{
lean_object* v___x_297_; lean_object* v___x_298_; lean_object* v___x_299_; 
v___x_297_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_298_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__98, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__98_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__98);
v___x_299_ = l_Lean_Name_str___override(v___x_298_, v___x_297_);
return v___x_299_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__100(void){
_start:
{
lean_object* v___x_300_; lean_object* v___x_301_; lean_object* v___x_302_; 
v___x_300_ = lean_unsigned_to_nat(68u);
v___x_301_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__99, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__99_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__99);
v___x_302_ = l_Lean_Name_num___override(v___x_301_, v___x_300_);
return v___x_302_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__101(void){
_start:
{
lean_object* v___x_303_; lean_object* v___x_304_; lean_object* v___x_305_; 
v___x_303_ = lean_box(0);
v___x_304_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__100, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__100_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__100);
v___x_305_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_305_, 0, v___x_304_);
lean_ctor_set(v___x_305_, 1, v___x_303_);
return v___x_305_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102(void){
_start:
{
lean_object* v___x_306_; lean_object* v___x_307_; lean_object* v___x_308_; 
v___x_306_ = lean_box(0);
v___x_307_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__101, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__101_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__101);
v___x_308_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_308_, 0, v___x_307_);
lean_ctor_set(v___x_308_, 1, v___x_306_);
return v___x_308_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105(void){
_start:
{
lean_object* v___x_311_; lean_object* v___x_312_; 
v___x_311_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__104));
v___x_312_ = l_String_toRawSubstring_x27(v___x_311_);
return v___x_312_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__113(void){
_start:
{
lean_object* v___x_333_; lean_object* v___x_334_; lean_object* v___x_335_; 
v___x_333_ = lean_unsigned_to_nat(2480054284u);
v___x_334_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__112));
v___x_335_ = l_Lean_Name_num___override(v___x_334_, v___x_333_);
return v___x_335_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__114(void){
_start:
{
lean_object* v___x_336_; lean_object* v___x_337_; lean_object* v___x_338_; 
v___x_336_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_337_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__113, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__113_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__113);
v___x_338_ = l_Lean_Name_str___override(v___x_337_, v___x_336_);
return v___x_338_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__115(void){
_start:
{
lean_object* v___x_339_; lean_object* v___x_340_; lean_object* v___x_341_; 
v___x_339_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_340_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__114, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__114_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__114);
v___x_341_ = l_Lean_Name_str___override(v___x_340_, v___x_339_);
return v___x_341_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__116(void){
_start:
{
lean_object* v___x_342_; lean_object* v___x_343_; lean_object* v___x_344_; 
v___x_342_ = lean_unsigned_to_nat(63u);
v___x_343_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__115, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__115_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__115);
v___x_344_ = l_Lean_Name_num___override(v___x_343_, v___x_342_);
return v___x_344_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__117(void){
_start:
{
lean_object* v___x_345_; lean_object* v___x_346_; lean_object* v___x_347_; 
v___x_345_ = lean_box(0);
v___x_346_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__116, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__116_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__116);
v___x_347_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_347_, 0, v___x_346_);
lean_ctor_set(v___x_347_, 1, v___x_345_);
return v___x_347_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118(void){
_start:
{
lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; 
v___x_348_ = lean_box(0);
v___x_349_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__117, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__117_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__117);
v___x_350_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_350_, 0, v___x_349_);
lean_ctor_set(v___x_350_, 1, v___x_348_);
return v___x_350_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120(void){
_start:
{
lean_object* v___x_352_; lean_object* v___x_353_; 
v___x_352_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__119));
v___x_353_ = l_String_toRawSubstring_x27(v___x_352_);
return v___x_353_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__128(void){
_start:
{
lean_object* v___x_374_; lean_object* v___x_375_; lean_object* v___x_376_; 
v___x_374_ = lean_unsigned_to_nat(2480054284u);
v___x_375_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__127));
v___x_376_ = l_Lean_Name_num___override(v___x_375_, v___x_374_);
return v___x_376_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__129(void){
_start:
{
lean_object* v___x_377_; lean_object* v___x_378_; lean_object* v___x_379_; 
v___x_377_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_378_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__128, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__128_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__128);
v___x_379_ = l_Lean_Name_str___override(v___x_378_, v___x_377_);
return v___x_379_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__130(void){
_start:
{
lean_object* v___x_380_; lean_object* v___x_381_; lean_object* v___x_382_; 
v___x_380_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_381_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__129, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__129_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__129);
v___x_382_ = l_Lean_Name_str___override(v___x_381_, v___x_380_);
return v___x_382_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__131(void){
_start:
{
lean_object* v___x_383_; lean_object* v___x_384_; lean_object* v___x_385_; 
v___x_383_ = lean_unsigned_to_nat(64u);
v___x_384_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__130, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__130_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__130);
v___x_385_ = l_Lean_Name_num___override(v___x_384_, v___x_383_);
return v___x_385_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__132(void){
_start:
{
lean_object* v___x_386_; lean_object* v___x_387_; lean_object* v___x_388_; 
v___x_386_ = lean_box(0);
v___x_387_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__131, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__131_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__131);
v___x_388_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_388_, 0, v___x_387_);
lean_ctor_set(v___x_388_, 1, v___x_386_);
return v___x_388_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133(void){
_start:
{
lean_object* v___x_389_; lean_object* v___x_390_; lean_object* v___x_391_; 
v___x_389_ = lean_box(0);
v___x_390_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__132, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__132_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__132);
v___x_391_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_391_, 0, v___x_390_);
lean_ctor_set(v___x_391_, 1, v___x_389_);
return v___x_391_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135(void){
_start:
{
lean_object* v___x_393_; lean_object* v___x_394_; 
v___x_393_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__134));
v___x_394_ = l_String_toRawSubstring_x27(v___x_393_);
return v___x_394_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__143(void){
_start:
{
lean_object* v___x_415_; lean_object* v___x_416_; lean_object* v___x_417_; 
v___x_415_ = lean_unsigned_to_nat(2480054284u);
v___x_416_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__142));
v___x_417_ = l_Lean_Name_num___override(v___x_416_, v___x_415_);
return v___x_417_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__144(void){
_start:
{
lean_object* v___x_418_; lean_object* v___x_419_; lean_object* v___x_420_; 
v___x_418_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_419_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__143, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__143_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__143);
v___x_420_ = l_Lean_Name_str___override(v___x_419_, v___x_418_);
return v___x_420_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__145(void){
_start:
{
lean_object* v___x_421_; lean_object* v___x_422_; lean_object* v___x_423_; 
v___x_421_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_422_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__144, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__144_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__144);
v___x_423_ = l_Lean_Name_str___override(v___x_422_, v___x_421_);
return v___x_423_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__146(void){
_start:
{
lean_object* v___x_424_; lean_object* v___x_425_; lean_object* v___x_426_; 
v___x_424_ = lean_unsigned_to_nat(65u);
v___x_425_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__145, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__145_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__145);
v___x_426_ = l_Lean_Name_num___override(v___x_425_, v___x_424_);
return v___x_426_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__147(void){
_start:
{
lean_object* v___x_427_; lean_object* v___x_428_; lean_object* v___x_429_; 
v___x_427_ = lean_box(0);
v___x_428_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__146, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__146_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__146);
v___x_429_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_429_, 0, v___x_428_);
lean_ctor_set(v___x_429_, 1, v___x_427_);
return v___x_429_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148(void){
_start:
{
lean_object* v___x_430_; lean_object* v___x_431_; lean_object* v___x_432_; 
v___x_430_ = lean_box(0);
v___x_431_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__147, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__147_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__147);
v___x_432_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_432_, 0, v___x_431_);
lean_ctor_set(v___x_432_, 1, v___x_430_);
return v___x_432_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150(void){
_start:
{
lean_object* v___x_434_; lean_object* v___x_435_; 
v___x_434_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__149));
v___x_435_ = l_String_toRawSubstring_x27(v___x_434_);
return v___x_435_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__158(void){
_start:
{
lean_object* v___x_456_; lean_object* v___x_457_; lean_object* v___x_458_; 
v___x_456_ = lean_unsigned_to_nat(2480054284u);
v___x_457_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__157));
v___x_458_ = l_Lean_Name_num___override(v___x_457_, v___x_456_);
return v___x_458_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__159(void){
_start:
{
lean_object* v___x_459_; lean_object* v___x_460_; lean_object* v___x_461_; 
v___x_459_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_460_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__158, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__158_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__158);
v___x_461_ = l_Lean_Name_str___override(v___x_460_, v___x_459_);
return v___x_461_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__160(void){
_start:
{
lean_object* v___x_462_; lean_object* v___x_463_; lean_object* v___x_464_; 
v___x_462_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_463_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__159, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__159_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__159);
v___x_464_ = l_Lean_Name_str___override(v___x_463_, v___x_462_);
return v___x_464_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__161(void){
_start:
{
lean_object* v___x_465_; lean_object* v___x_466_; lean_object* v___x_467_; 
v___x_465_ = lean_unsigned_to_nat(66u);
v___x_466_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__160, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__160_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__160);
v___x_467_ = l_Lean_Name_num___override(v___x_466_, v___x_465_);
return v___x_467_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__162(void){
_start:
{
lean_object* v___x_468_; lean_object* v___x_469_; lean_object* v___x_470_; 
v___x_468_ = lean_box(0);
v___x_469_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__161, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__161_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__161);
v___x_470_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_470_, 0, v___x_469_);
lean_ctor_set(v___x_470_, 1, v___x_468_);
return v___x_470_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163(void){
_start:
{
lean_object* v___x_471_; lean_object* v___x_472_; lean_object* v___x_473_; 
v___x_471_ = lean_box(0);
v___x_472_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__162, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__162_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__162);
v___x_473_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_473_, 0, v___x_472_);
lean_ctor_set(v___x_473_, 1, v___x_471_);
return v___x_473_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165(void){
_start:
{
lean_object* v___x_475_; lean_object* v___x_476_; 
v___x_475_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__164));
v___x_476_ = l_String_toRawSubstring_x27(v___x_475_);
return v___x_476_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__173(void){
_start:
{
lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; 
v___x_497_ = lean_unsigned_to_nat(2480054284u);
v___x_498_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__172));
v___x_499_ = l_Lean_Name_num___override(v___x_498_, v___x_497_);
return v___x_499_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__174(void){
_start:
{
lean_object* v___x_500_; lean_object* v___x_501_; lean_object* v___x_502_; 
v___x_500_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_501_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__173, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__173_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__173);
v___x_502_ = l_Lean_Name_str___override(v___x_501_, v___x_500_);
return v___x_502_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__175(void){
_start:
{
lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; 
v___x_503_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_504_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__174, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__174_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__174);
v___x_505_ = l_Lean_Name_str___override(v___x_504_, v___x_503_);
return v___x_505_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__176(void){
_start:
{
lean_object* v___x_506_; lean_object* v___x_507_; lean_object* v___x_508_; 
v___x_506_ = lean_unsigned_to_nat(67u);
v___x_507_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__175, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__175_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__175);
v___x_508_ = l_Lean_Name_num___override(v___x_507_, v___x_506_);
return v___x_508_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__177(void){
_start:
{
lean_object* v___x_509_; lean_object* v___x_510_; lean_object* v___x_511_; 
v___x_509_ = lean_box(0);
v___x_510_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__176, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__176_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__176);
v___x_511_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_511_, 0, v___x_510_);
lean_ctor_set(v___x_511_, 1, v___x_509_);
return v___x_511_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178(void){
_start:
{
lean_object* v___x_512_; lean_object* v___x_513_; lean_object* v___x_514_; 
v___x_512_ = lean_box(0);
v___x_513_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__177, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__177_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__177);
v___x_514_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_514_, 0, v___x_513_);
lean_ctor_set(v___x_514_, 1, v___x_512_);
return v___x_514_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180(void){
_start:
{
lean_object* v___x_516_; lean_object* v___x_517_; 
v___x_516_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__179));
v___x_517_ = l_String_toRawSubstring_x27(v___x_516_);
return v___x_517_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__188(void){
_start:
{
lean_object* v___x_538_; lean_object* v___x_539_; lean_object* v___x_540_; 
v___x_538_ = lean_unsigned_to_nat(2480054284u);
v___x_539_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__187));
v___x_540_ = l_Lean_Name_num___override(v___x_539_, v___x_538_);
return v___x_540_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__189(void){
_start:
{
lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; 
v___x_541_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__24));
v___x_542_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__188, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__188_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__188);
v___x_543_ = l_Lean_Name_str___override(v___x_542_, v___x_541_);
return v___x_543_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__190(void){
_start:
{
lean_object* v___x_544_; lean_object* v___x_545_; lean_object* v___x_546_; 
v___x_544_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__26));
v___x_545_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__189, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__189_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__189);
v___x_546_ = l_Lean_Name_str___override(v___x_545_, v___x_544_);
return v___x_546_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__191(void){
_start:
{
lean_object* v___x_547_; lean_object* v___x_548_; lean_object* v___x_549_; 
v___x_547_ = lean_unsigned_to_nat(70u);
v___x_548_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__190, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__190_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__190);
v___x_549_ = l_Lean_Name_num___override(v___x_548_, v___x_547_);
return v___x_549_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__192(void){
_start:
{
lean_object* v___x_550_; lean_object* v___x_551_; lean_object* v___x_552_; 
v___x_550_ = lean_box(0);
v___x_551_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__191, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__191_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__191);
v___x_552_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_552_, 0, v___x_551_);
lean_ctor_set(v___x_552_, 1, v___x_550_);
return v___x_552_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193(void){
_start:
{
lean_object* v___x_553_; lean_object* v___x_554_; lean_object* v___x_555_; 
v___x_553_ = lean_box(0);
v___x_554_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__192, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__192_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__192);
v___x_555_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_555_, 0, v___x_554_);
lean_ctor_set(v___x_555_, 1, v___x_553_);
return v___x_555_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1(lean_object* v_x_556_, lean_object* v_a_557_, lean_object* v_a_558_){
_start:
{
lean_object* v___x_559_; lean_object* v___x_560_; uint8_t v___x_561_; 
v___x_559_ = lean_box(0);
v___x_560_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__18));
v___x_561_ = l_Lean_Syntax_isOfKind(v_x_556_, v___x_560_);
if (v___x_561_ == 0)
{
lean_object* v___x_562_; lean_object* v___x_563_; 
v___x_562_ = lean_box(1);
v___x_563_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_563_, 0, v___x_562_);
lean_ctor_set(v___x_563_, 1, v_a_558_);
return v___x_563_;
}
else
{
lean_object* v_quotContext_564_; lean_object* v_currMacroScope_565_; lean_object* v_ref_566_; uint8_t v___x_567_; lean_object* v___x_568_; lean_object* v___x_569_; lean_object* v___x_570_; lean_object* v___x_571_; lean_object* v___x_572_; lean_object* v___x_573_; lean_object* v___x_574_; lean_object* v___x_575_; lean_object* v___x_576_; lean_object* v___x_577_; lean_object* v___x_578_; lean_object* v___x_579_; lean_object* v___x_580_; lean_object* v___x_581_; lean_object* v___x_582_; lean_object* v___x_583_; lean_object* v___x_584_; lean_object* v___x_585_; lean_object* v___x_586_; lean_object* v___x_587_; lean_object* v___x_588_; lean_object* v___x_589_; lean_object* v___x_590_; lean_object* v___x_591_; lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; lean_object* v___x_619_; lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; lean_object* v___x_623_; lean_object* v___x_624_; lean_object* v___x_625_; lean_object* v___x_626_; lean_object* v___x_627_; lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; lean_object* v___x_631_; lean_object* v___x_632_; lean_object* v___x_633_; lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; lean_object* v___x_637_; lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; lean_object* v___x_641_; lean_object* v___x_642_; lean_object* v___x_643_; lean_object* v___x_644_; lean_object* v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; lean_object* v___x_653_; lean_object* v___x_654_; lean_object* v___x_655_; lean_object* v___x_656_; lean_object* v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v___x_661_; 
v_quotContext_564_ = lean_ctor_get(v_a_557_, 1);
v_currMacroScope_565_ = lean_ctor_get(v_a_557_, 2);
v_ref_566_ = lean_ctor_get(v_a_557_, 5);
v___x_567_ = 0;
v___x_568_ = l_Lean_SourceInfo_fromRef(v_ref_566_, v___x_567_);
v___x_569_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
v___x_570_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__6);
v___x_571_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__7));
lean_inc_n(v_currMacroScope_565_, 13);
lean_inc_n(v_quotContext_564_, 13);
v___x_572_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_571_, v_currMacroScope_565_);
v___x_573_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__10));
lean_inc_n(v___x_568_, 21);
v___x_574_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_574_, 0, v___x_568_);
lean_ctor_set(v___x_574_, 1, v___x_570_);
lean_ctor_set(v___x_574_, 2, v___x_572_);
lean_ctor_set(v___x_574_, 3, v___x_573_);
v___x_575_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__12));
v___x_576_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14);
v___x_577_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_578_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_577_, v_currMacroScope_565_);
v___x_579_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30);
v___x_580_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_580_, 0, v___x_568_);
lean_ctor_set(v___x_580_, 1, v___x_576_);
lean_ctor_set(v___x_580_, 2, v___x_578_);
lean_ctor_set(v___x_580_, 3, v___x_579_);
v___x_581_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32);
v___x_582_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_583_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_582_, v_currMacroScope_565_);
v___x_584_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45);
v___x_585_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_585_, 0, v___x_568_);
lean_ctor_set(v___x_585_, 1, v___x_581_);
lean_ctor_set(v___x_585_, 2, v___x_583_);
lean_ctor_set(v___x_585_, 3, v___x_584_);
v___x_586_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47);
v___x_587_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_588_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_587_, v_currMacroScope_565_);
v___x_589_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60);
v___x_590_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_590_, 0, v___x_568_);
lean_ctor_set(v___x_590_, 1, v___x_586_);
lean_ctor_set(v___x_590_, 2, v___x_588_);
lean_ctor_set(v___x_590_, 3, v___x_589_);
v___x_591_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62));
v___x_592_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64));
v___x_593_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__65));
v___x_594_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_594_, 0, v___x_568_);
lean_ctor_set(v___x_594_, 1, v___x_593_);
v___x_595_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__67));
v___x_596_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69);
v___x_597_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_559_, v_currMacroScope_565_);
v___x_598_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__80));
v___x_599_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_599_, 0, v___x_568_);
lean_ctor_set(v___x_599_, 1, v___x_596_);
lean_ctor_set(v___x_599_, 2, v___x_597_);
lean_ctor_set(v___x_599_, 3, v___x_598_);
v___x_600_ = l_Lean_Syntax_node1(v___x_568_, v___x_595_, v___x_599_);
v___x_601_ = l_Lean_Syntax_node2(v___x_568_, v___x_592_, v___x_594_, v___x_600_);
v___x_602_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82);
v___x_603_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83));
v___x_604_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_603_, v_currMacroScope_565_);
v___x_605_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__87));
v___x_606_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_606_, 0, v___x_568_);
lean_ctor_set(v___x_606_, 1, v___x_602_);
lean_ctor_set(v___x_606_, 2, v___x_604_);
lean_ctor_set(v___x_606_, 3, v___x_605_);
v___x_607_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89);
v___x_608_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_609_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_608_, v_currMacroScope_565_);
v___x_610_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102);
v___x_611_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_611_, 0, v___x_568_);
lean_ctor_set(v___x_611_, 1, v___x_607_);
lean_ctor_set(v___x_611_, 2, v___x_609_);
lean_ctor_set(v___x_611_, 3, v___x_610_);
v___x_612_ = l_Lean_Syntax_node1(v___x_568_, v___x_575_, v___x_611_);
v___x_613_ = l_Lean_Syntax_node2(v___x_568_, v___x_569_, v___x_606_, v___x_612_);
v___x_614_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__103));
v___x_615_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_615_, 0, v___x_568_);
lean_ctor_set(v___x_615_, 1, v___x_614_);
v___x_616_ = l_Lean_Syntax_node3(v___x_568_, v___x_591_, v___x_601_, v___x_613_, v___x_615_);
v___x_617_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105);
v___x_618_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106));
v___x_619_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_618_, v_currMacroScope_565_);
v___x_620_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118);
v___x_621_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_621_, 0, v___x_568_);
lean_ctor_set(v___x_621_, 1, v___x_617_);
lean_ctor_set(v___x_621_, 2, v___x_619_);
lean_ctor_set(v___x_621_, 3, v___x_620_);
v___x_622_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120);
v___x_623_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121));
v___x_624_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_623_, v_currMacroScope_565_);
v___x_625_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133);
v___x_626_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_626_, 0, v___x_568_);
lean_ctor_set(v___x_626_, 1, v___x_622_);
lean_ctor_set(v___x_626_, 2, v___x_624_);
lean_ctor_set(v___x_626_, 3, v___x_625_);
v___x_627_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135);
v___x_628_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136));
v___x_629_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_628_, v_currMacroScope_565_);
v___x_630_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148);
v___x_631_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_631_, 0, v___x_568_);
lean_ctor_set(v___x_631_, 1, v___x_627_);
lean_ctor_set(v___x_631_, 2, v___x_629_);
lean_ctor_set(v___x_631_, 3, v___x_630_);
v___x_632_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150);
v___x_633_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151));
v___x_634_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_633_, v_currMacroScope_565_);
v___x_635_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163);
v___x_636_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_636_, 0, v___x_568_);
lean_ctor_set(v___x_636_, 1, v___x_632_);
lean_ctor_set(v___x_636_, 2, v___x_634_);
lean_ctor_set(v___x_636_, 3, v___x_635_);
v___x_637_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165);
v___x_638_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166));
v___x_639_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_638_, v_currMacroScope_565_);
v___x_640_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178);
v___x_641_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_641_, 0, v___x_568_);
lean_ctor_set(v___x_641_, 1, v___x_637_);
lean_ctor_set(v___x_641_, 2, v___x_639_);
lean_ctor_set(v___x_641_, 3, v___x_640_);
v___x_642_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180);
v___x_643_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__181));
v___x_644_ = l_Lean_addMacroScope(v_quotContext_564_, v___x_643_, v_currMacroScope_565_);
v___x_645_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193);
v___x_646_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_646_, 0, v___x_568_);
lean_ctor_set(v___x_646_, 1, v___x_642_);
lean_ctor_set(v___x_646_, 2, v___x_644_);
lean_ctor_set(v___x_646_, 3, v___x_645_);
v___x_647_ = lean_unsigned_to_nat(10u);
v___x_648_ = lean_mk_empty_array_with_capacity(v___x_647_);
v___x_649_ = lean_array_push(v___x_648_, v___x_580_);
v___x_650_ = lean_array_push(v___x_649_, v___x_585_);
v___x_651_ = lean_array_push(v___x_650_, v___x_590_);
v___x_652_ = lean_array_push(v___x_651_, v___x_616_);
v___x_653_ = lean_array_push(v___x_652_, v___x_621_);
v___x_654_ = lean_array_push(v___x_653_, v___x_626_);
v___x_655_ = lean_array_push(v___x_654_, v___x_631_);
v___x_656_ = lean_array_push(v___x_655_, v___x_636_);
v___x_657_ = lean_array_push(v___x_656_, v___x_641_);
v___x_658_ = lean_array_push(v___x_657_, v___x_646_);
v___x_659_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_659_, 0, v___x_568_);
lean_ctor_set(v___x_659_, 1, v___x_575_);
lean_ctor_set(v___x_659_, 2, v___x_658_);
v___x_660_ = l_Lean_Syntax_node2(v___x_568_, v___x_569_, v___x_574_, v___x_659_);
v___x_661_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_661_, 0, v___x_660_);
lean_ctor_set(v___x_661_, 1, v_a_558_);
return v___x_661_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___boxed(lean_object* v_x_662_, lean_object* v_a_663_, lean_object* v_a_664_){
_start:
{
lean_object* v_res_665_; 
v_res_665_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1(v_x_662_, v_a_663_, v_a_664_);
lean_dec_ref(v_a_663_);
return v_res_665_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1(lean_object* v_x_669_, lean_object* v_a_670_, lean_object* v_a_671_){
_start:
{
lean_object* v___x_672_; uint8_t v___x_673_; 
v___x_672_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
lean_inc(v_x_669_);
v___x_673_ = l_Lean_Syntax_isOfKind(v_x_669_, v___x_672_);
if (v___x_673_ == 0)
{
lean_object* v___x_674_; lean_object* v___x_675_; 
lean_dec(v_x_669_);
v___x_674_ = lean_box(0);
v___x_675_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_675_, 0, v___x_674_);
lean_ctor_set(v___x_675_, 1, v_a_671_);
return v___x_675_;
}
else
{
lean_object* v___x_676_; lean_object* v___x_677_; lean_object* v___x_678_; uint8_t v___x_679_; 
v___x_676_ = lean_unsigned_to_nat(0u);
v___x_677_ = l_Lean_Syntax_getArg(v_x_669_, v___x_676_);
v___x_678_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__1));
lean_inc(v___x_677_);
v___x_679_ = l_Lean_Syntax_isOfKind(v___x_677_, v___x_678_);
if (v___x_679_ == 0)
{
lean_object* v___x_680_; lean_object* v___x_681_; 
lean_dec(v___x_677_);
lean_dec(v_x_669_);
v___x_680_ = lean_box(0);
v___x_681_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_681_, 0, v___x_680_);
lean_ctor_set(v___x_681_, 1, v_a_671_);
return v___x_681_;
}
else
{
lean_object* v___x_682_; lean_object* v___x_683_; lean_object* v___x_684_; uint8_t v___x_685_; 
v___x_682_ = lean_unsigned_to_nat(1u);
v___x_683_ = l_Lean_Syntax_getArg(v_x_669_, v___x_682_);
lean_dec(v_x_669_);
v___x_684_ = lean_unsigned_to_nat(10u);
lean_inc(v___x_683_);
v___x_685_ = l_Lean_Syntax_matchesNull(v___x_683_, v___x_684_);
if (v___x_685_ == 0)
{
lean_object* v___x_686_; lean_object* v___x_687_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_686_ = lean_box(0);
v___x_687_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_687_, 0, v___x_686_);
lean_ctor_set(v___x_687_, 1, v_a_671_);
return v___x_687_;
}
else
{
lean_object* v___x_688_; lean_object* v___x_689_; uint8_t v___x_690_; 
v___x_688_ = l_Lean_Syntax_getArg(v___x_683_, v___x_676_);
v___x_689_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_690_ = l_Lean_Syntax_matchesIdent(v___x_688_, v___x_689_);
lean_dec(v___x_688_);
if (v___x_690_ == 0)
{
lean_object* v___x_691_; lean_object* v___x_692_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_691_ = lean_box(0);
v___x_692_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_692_, 0, v___x_691_);
lean_ctor_set(v___x_692_, 1, v_a_671_);
return v___x_692_;
}
else
{
lean_object* v___x_693_; lean_object* v___x_694_; uint8_t v___x_695_; 
v___x_693_ = l_Lean_Syntax_getArg(v___x_683_, v___x_682_);
v___x_694_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_695_ = l_Lean_Syntax_matchesIdent(v___x_693_, v___x_694_);
lean_dec(v___x_693_);
if (v___x_695_ == 0)
{
lean_object* v___x_696_; lean_object* v___x_697_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_696_ = lean_box(0);
v___x_697_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_697_, 0, v___x_696_);
lean_ctor_set(v___x_697_, 1, v_a_671_);
return v___x_697_;
}
else
{
lean_object* v___x_698_; lean_object* v___x_699_; lean_object* v___x_700_; uint8_t v___x_701_; 
v___x_698_ = lean_unsigned_to_nat(2u);
v___x_699_ = l_Lean_Syntax_getArg(v___x_683_, v___x_698_);
v___x_700_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_701_ = l_Lean_Syntax_matchesIdent(v___x_699_, v___x_700_);
lean_dec(v___x_699_);
if (v___x_701_ == 0)
{
lean_object* v___x_702_; lean_object* v___x_703_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_702_ = lean_box(0);
v___x_703_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_703_, 0, v___x_702_);
lean_ctor_set(v___x_703_, 1, v_a_671_);
return v___x_703_;
}
else
{
lean_object* v___x_704_; lean_object* v___x_705_; uint8_t v___x_706_; 
v___x_704_ = lean_unsigned_to_nat(3u);
v___x_705_ = l_Lean_Syntax_getArg(v___x_683_, v___x_704_);
lean_inc(v___x_705_);
v___x_706_ = l_Lean_Syntax_isOfKind(v___x_705_, v___x_672_);
if (v___x_706_ == 0)
{
lean_object* v___x_707_; lean_object* v___x_708_; 
lean_dec(v___x_705_);
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_707_ = lean_box(0);
v___x_708_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_708_, 0, v___x_707_);
lean_ctor_set(v___x_708_, 1, v_a_671_);
return v___x_708_;
}
else
{
lean_object* v___x_709_; lean_object* v___x_710_; uint8_t v___x_711_; 
v___x_709_ = l_Lean_Syntax_getArg(v___x_705_, v___x_676_);
v___x_710_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83));
v___x_711_ = l_Lean_Syntax_matchesIdent(v___x_709_, v___x_710_);
lean_dec(v___x_709_);
if (v___x_711_ == 0)
{
lean_object* v___x_712_; lean_object* v___x_713_; 
lean_dec(v___x_705_);
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_712_ = lean_box(0);
v___x_713_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_713_, 0, v___x_712_);
lean_ctor_set(v___x_713_, 1, v_a_671_);
return v___x_713_;
}
else
{
lean_object* v___x_714_; uint8_t v___x_715_; 
v___x_714_ = l_Lean_Syntax_getArg(v___x_705_, v___x_682_);
lean_dec(v___x_705_);
lean_inc(v___x_714_);
v___x_715_ = l_Lean_Syntax_matchesNull(v___x_714_, v___x_682_);
if (v___x_715_ == 0)
{
lean_object* v___x_716_; lean_object* v___x_717_; 
lean_dec(v___x_714_);
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_716_ = lean_box(0);
v___x_717_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_717_, 0, v___x_716_);
lean_ctor_set(v___x_717_, 1, v_a_671_);
return v___x_717_;
}
else
{
lean_object* v___x_718_; lean_object* v___x_719_; uint8_t v___x_720_; 
v___x_718_ = l_Lean_Syntax_getArg(v___x_714_, v___x_676_);
lean_dec(v___x_714_);
v___x_719_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_720_ = l_Lean_Syntax_matchesIdent(v___x_718_, v___x_719_);
lean_dec(v___x_718_);
if (v___x_720_ == 0)
{
lean_object* v___x_721_; lean_object* v___x_722_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_721_ = lean_box(0);
v___x_722_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_722_, 0, v___x_721_);
lean_ctor_set(v___x_722_, 1, v_a_671_);
return v___x_722_;
}
else
{
lean_object* v___x_723_; lean_object* v___x_724_; lean_object* v___x_725_; uint8_t v___x_726_; 
v___x_723_ = lean_unsigned_to_nat(4u);
v___x_724_ = l_Lean_Syntax_getArg(v___x_683_, v___x_723_);
v___x_725_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106));
v___x_726_ = l_Lean_Syntax_matchesIdent(v___x_724_, v___x_725_);
lean_dec(v___x_724_);
if (v___x_726_ == 0)
{
lean_object* v___x_727_; lean_object* v___x_728_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_727_ = lean_box(0);
v___x_728_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_728_, 0, v___x_727_);
lean_ctor_set(v___x_728_, 1, v_a_671_);
return v___x_728_;
}
else
{
lean_object* v___x_729_; lean_object* v___x_730_; lean_object* v___x_731_; uint8_t v___x_732_; 
v___x_729_ = lean_unsigned_to_nat(5u);
v___x_730_ = l_Lean_Syntax_getArg(v___x_683_, v___x_729_);
v___x_731_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121));
v___x_732_ = l_Lean_Syntax_matchesIdent(v___x_730_, v___x_731_);
lean_dec(v___x_730_);
if (v___x_732_ == 0)
{
lean_object* v___x_733_; lean_object* v___x_734_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_733_ = lean_box(0);
v___x_734_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_734_, 0, v___x_733_);
lean_ctor_set(v___x_734_, 1, v_a_671_);
return v___x_734_;
}
else
{
lean_object* v___x_735_; lean_object* v___x_736_; lean_object* v___x_737_; uint8_t v___x_738_; 
v___x_735_ = lean_unsigned_to_nat(6u);
v___x_736_ = l_Lean_Syntax_getArg(v___x_683_, v___x_735_);
v___x_737_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136));
v___x_738_ = l_Lean_Syntax_matchesIdent(v___x_736_, v___x_737_);
lean_dec(v___x_736_);
if (v___x_738_ == 0)
{
lean_object* v___x_739_; lean_object* v___x_740_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_739_ = lean_box(0);
v___x_740_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_740_, 0, v___x_739_);
lean_ctor_set(v___x_740_, 1, v_a_671_);
return v___x_740_;
}
else
{
lean_object* v___x_741_; lean_object* v___x_742_; lean_object* v___x_743_; uint8_t v___x_744_; 
v___x_741_ = lean_unsigned_to_nat(7u);
v___x_742_ = l_Lean_Syntax_getArg(v___x_683_, v___x_741_);
v___x_743_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151));
v___x_744_ = l_Lean_Syntax_matchesIdent(v___x_742_, v___x_743_);
lean_dec(v___x_742_);
if (v___x_744_ == 0)
{
lean_object* v___x_745_; lean_object* v___x_746_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_745_ = lean_box(0);
v___x_746_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_746_, 0, v___x_745_);
lean_ctor_set(v___x_746_, 1, v_a_671_);
return v___x_746_;
}
else
{
lean_object* v___x_747_; lean_object* v___x_748_; lean_object* v___x_749_; uint8_t v___x_750_; 
v___x_747_ = lean_unsigned_to_nat(8u);
v___x_748_ = l_Lean_Syntax_getArg(v___x_683_, v___x_747_);
v___x_749_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166));
v___x_750_ = l_Lean_Syntax_matchesIdent(v___x_748_, v___x_749_);
lean_dec(v___x_748_);
if (v___x_750_ == 0)
{
lean_object* v___x_751_; lean_object* v___x_752_; 
lean_dec(v___x_683_);
lean_dec(v___x_677_);
v___x_751_ = lean_box(0);
v___x_752_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_752_, 0, v___x_751_);
lean_ctor_set(v___x_752_, 1, v_a_671_);
return v___x_752_;
}
else
{
lean_object* v___x_753_; lean_object* v___x_754_; lean_object* v___x_755_; uint8_t v___x_756_; 
v___x_753_ = lean_unsigned_to_nat(9u);
v___x_754_ = l_Lean_Syntax_getArg(v___x_683_, v___x_753_);
lean_dec(v___x_683_);
v___x_755_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__181));
v___x_756_ = l_Lean_Syntax_matchesIdent(v___x_754_, v___x_755_);
lean_dec(v___x_754_);
if (v___x_756_ == 0)
{
lean_object* v___x_757_; lean_object* v___x_758_; 
lean_dec(v___x_677_);
v___x_757_ = lean_box(0);
v___x_758_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_758_, 0, v___x_757_);
lean_ctor_set(v___x_758_, 1, v_a_671_);
return v___x_758_;
}
else
{
lean_object* v_ref_759_; uint8_t v___x_760_; lean_object* v___x_761_; lean_object* v___x_762_; lean_object* v___x_763_; lean_object* v___x_764_; lean_object* v___x_765_; lean_object* v___x_766_; 
v_ref_759_ = l_Lean_replaceRef(v___x_677_, v_a_670_);
lean_dec(v___x_677_);
v___x_760_ = 0;
v___x_761_ = l_Lean_SourceInfo_fromRef(v_ref_759_, v___x_760_);
lean_dec(v_ref_759_);
v___x_762_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__18));
v___x_763_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__19));
lean_inc(v___x_761_);
v___x_764_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_764_, 0, v___x_761_);
lean_ctor_set(v___x_764_, 1, v___x_763_);
v___x_765_ = l_Lean_Syntax_node1(v___x_761_, v___x_762_, v___x_764_);
v___x_766_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_766_, 0, v___x_765_);
lean_ctor_set(v___x_766_, 1, v_a_671_);
return v___x_766_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___boxed(lean_object* v_x_767_, lean_object* v_a_768_, lean_object* v_a_769_){
_start:
{
lean_object* v_res_770_; 
v_res_770_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1(v_x_767_, v_a_768_, v_a_769_);
lean_dec(v_a_768_);
return v_res_770_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__1(void){
_start:
{
lean_object* v___x_784_; lean_object* v___x_785_; 
v___x_784_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__0));
v___x_785_ = l_String_toRawSubstring_x27(v___x_784_);
return v___x_785_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1(lean_object* v_x_800_, lean_object* v_a_801_, lean_object* v_a_802_){
_start:
{
lean_object* v___x_803_; lean_object* v___x_804_; uint8_t v___x_805_; 
v___x_803_ = lean_box(0);
v___x_804_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1));
v___x_805_ = l_Lean_Syntax_isOfKind(v_x_800_, v___x_804_);
if (v___x_805_ == 0)
{
lean_object* v___x_806_; lean_object* v___x_807_; 
v___x_806_ = lean_box(1);
v___x_807_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_807_, 0, v___x_806_);
lean_ctor_set(v___x_807_, 1, v_a_802_);
return v___x_807_;
}
else
{
lean_object* v_quotContext_808_; lean_object* v_currMacroScope_809_; lean_object* v_ref_810_; uint8_t v___x_811_; lean_object* v___x_812_; lean_object* v___x_813_; lean_object* v___x_814_; lean_object* v___x_815_; lean_object* v___x_816_; lean_object* v___x_817_; lean_object* v___x_818_; lean_object* v___x_819_; lean_object* v___x_820_; lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; lean_object* v___x_824_; lean_object* v___x_825_; lean_object* v___x_826_; lean_object* v___x_827_; lean_object* v___x_828_; lean_object* v___x_829_; lean_object* v___x_830_; lean_object* v___x_831_; lean_object* v___x_832_; lean_object* v___x_833_; lean_object* v___x_834_; lean_object* v___x_835_; lean_object* v___x_836_; lean_object* v___x_837_; lean_object* v___x_838_; lean_object* v___x_839_; lean_object* v___x_840_; lean_object* v___x_841_; lean_object* v___x_842_; lean_object* v___x_843_; lean_object* v___x_844_; lean_object* v___x_845_; lean_object* v___x_846_; lean_object* v___x_847_; lean_object* v___x_848_; lean_object* v___x_849_; lean_object* v___x_850_; lean_object* v___x_851_; lean_object* v___x_852_; lean_object* v___x_853_; lean_object* v___x_854_; lean_object* v___x_855_; lean_object* v___x_856_; lean_object* v___x_857_; lean_object* v___x_858_; lean_object* v___x_859_; lean_object* v___x_860_; lean_object* v___x_861_; lean_object* v___x_862_; lean_object* v___x_863_; lean_object* v___x_864_; lean_object* v___x_865_; lean_object* v___x_866_; lean_object* v___x_867_; lean_object* v___x_868_; lean_object* v___x_869_; lean_object* v___x_870_; lean_object* v___x_871_; lean_object* v___x_872_; lean_object* v___x_873_; lean_object* v___x_874_; lean_object* v___x_875_; lean_object* v___x_876_; lean_object* v___x_877_; lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; lean_object* v___x_881_; lean_object* v___x_882_; lean_object* v___x_883_; lean_object* v___x_884_; lean_object* v___x_885_; lean_object* v___x_886_; lean_object* v___x_887_; lean_object* v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; lean_object* v___x_891_; lean_object* v___x_892_; lean_object* v___x_893_; lean_object* v___x_894_; lean_object* v___x_895_; lean_object* v___x_896_; lean_object* v___x_897_; lean_object* v___x_898_; lean_object* v___x_899_; lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; lean_object* v___x_903_; lean_object* v___x_904_; lean_object* v___x_905_; 
v_quotContext_808_ = lean_ctor_get(v_a_801_, 1);
v_currMacroScope_809_ = lean_ctor_get(v_a_801_, 2);
v_ref_810_ = lean_ctor_get(v_a_801_, 5);
v___x_811_ = 0;
v___x_812_ = l_Lean_SourceInfo_fromRef(v_ref_810_, v___x_811_);
v___x_813_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
v___x_814_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__1);
v___x_815_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__2));
lean_inc_n(v_currMacroScope_809_, 13);
lean_inc_n(v_quotContext_808_, 13);
v___x_816_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_815_, v_currMacroScope_809_);
v___x_817_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___closed__5));
lean_inc_n(v___x_812_, 21);
v___x_818_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_818_, 0, v___x_812_);
lean_ctor_set(v___x_818_, 1, v___x_814_);
lean_ctor_set(v___x_818_, 2, v___x_816_);
lean_ctor_set(v___x_818_, 3, v___x_817_);
v___x_819_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__12));
v___x_820_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14);
v___x_821_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_822_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_821_, v_currMacroScope_809_);
v___x_823_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30);
v___x_824_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_824_, 0, v___x_812_);
lean_ctor_set(v___x_824_, 1, v___x_820_);
lean_ctor_set(v___x_824_, 2, v___x_822_);
lean_ctor_set(v___x_824_, 3, v___x_823_);
v___x_825_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32);
v___x_826_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_827_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_826_, v_currMacroScope_809_);
v___x_828_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45);
v___x_829_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_829_, 0, v___x_812_);
lean_ctor_set(v___x_829_, 1, v___x_825_);
lean_ctor_set(v___x_829_, 2, v___x_827_);
lean_ctor_set(v___x_829_, 3, v___x_828_);
v___x_830_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47);
v___x_831_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_832_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_831_, v_currMacroScope_809_);
v___x_833_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60);
v___x_834_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_834_, 0, v___x_812_);
lean_ctor_set(v___x_834_, 1, v___x_830_);
lean_ctor_set(v___x_834_, 2, v___x_832_);
lean_ctor_set(v___x_834_, 3, v___x_833_);
v___x_835_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62));
v___x_836_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64));
v___x_837_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__65));
v___x_838_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_838_, 0, v___x_812_);
lean_ctor_set(v___x_838_, 1, v___x_837_);
v___x_839_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__67));
v___x_840_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69);
v___x_841_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_803_, v_currMacroScope_809_);
v___x_842_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__80));
v___x_843_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_843_, 0, v___x_812_);
lean_ctor_set(v___x_843_, 1, v___x_840_);
lean_ctor_set(v___x_843_, 2, v___x_841_);
lean_ctor_set(v___x_843_, 3, v___x_842_);
v___x_844_ = l_Lean_Syntax_node1(v___x_812_, v___x_839_, v___x_843_);
v___x_845_ = l_Lean_Syntax_node2(v___x_812_, v___x_836_, v___x_838_, v___x_844_);
v___x_846_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82);
v___x_847_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83));
v___x_848_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_847_, v_currMacroScope_809_);
v___x_849_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__87));
v___x_850_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_850_, 0, v___x_812_);
lean_ctor_set(v___x_850_, 1, v___x_846_);
lean_ctor_set(v___x_850_, 2, v___x_848_);
lean_ctor_set(v___x_850_, 3, v___x_849_);
v___x_851_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89);
v___x_852_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_853_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_852_, v_currMacroScope_809_);
v___x_854_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102);
v___x_855_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_855_, 0, v___x_812_);
lean_ctor_set(v___x_855_, 1, v___x_851_);
lean_ctor_set(v___x_855_, 2, v___x_853_);
lean_ctor_set(v___x_855_, 3, v___x_854_);
v___x_856_ = l_Lean_Syntax_node1(v___x_812_, v___x_819_, v___x_855_);
v___x_857_ = l_Lean_Syntax_node2(v___x_812_, v___x_813_, v___x_850_, v___x_856_);
v___x_858_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__103));
v___x_859_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_859_, 0, v___x_812_);
lean_ctor_set(v___x_859_, 1, v___x_858_);
v___x_860_ = l_Lean_Syntax_node3(v___x_812_, v___x_835_, v___x_845_, v___x_857_, v___x_859_);
v___x_861_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105);
v___x_862_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106));
v___x_863_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_862_, v_currMacroScope_809_);
v___x_864_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118);
v___x_865_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_865_, 0, v___x_812_);
lean_ctor_set(v___x_865_, 1, v___x_861_);
lean_ctor_set(v___x_865_, 2, v___x_863_);
lean_ctor_set(v___x_865_, 3, v___x_864_);
v___x_866_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120);
v___x_867_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121));
v___x_868_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_867_, v_currMacroScope_809_);
v___x_869_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133);
v___x_870_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_870_, 0, v___x_812_);
lean_ctor_set(v___x_870_, 1, v___x_866_);
lean_ctor_set(v___x_870_, 2, v___x_868_);
lean_ctor_set(v___x_870_, 3, v___x_869_);
v___x_871_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135);
v___x_872_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136));
v___x_873_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_872_, v_currMacroScope_809_);
v___x_874_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148);
v___x_875_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_875_, 0, v___x_812_);
lean_ctor_set(v___x_875_, 1, v___x_871_);
lean_ctor_set(v___x_875_, 2, v___x_873_);
lean_ctor_set(v___x_875_, 3, v___x_874_);
v___x_876_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150);
v___x_877_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151));
v___x_878_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_877_, v_currMacroScope_809_);
v___x_879_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163);
v___x_880_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_880_, 0, v___x_812_);
lean_ctor_set(v___x_880_, 1, v___x_876_);
lean_ctor_set(v___x_880_, 2, v___x_878_);
lean_ctor_set(v___x_880_, 3, v___x_879_);
v___x_881_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165);
v___x_882_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166));
v___x_883_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_882_, v_currMacroScope_809_);
v___x_884_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178);
v___x_885_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_885_, 0, v___x_812_);
lean_ctor_set(v___x_885_, 1, v___x_881_);
lean_ctor_set(v___x_885_, 2, v___x_883_);
lean_ctor_set(v___x_885_, 3, v___x_884_);
v___x_886_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180);
v___x_887_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__181));
v___x_888_ = l_Lean_addMacroScope(v_quotContext_808_, v___x_887_, v_currMacroScope_809_);
v___x_889_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193);
v___x_890_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_890_, 0, v___x_812_);
lean_ctor_set(v___x_890_, 1, v___x_886_);
lean_ctor_set(v___x_890_, 2, v___x_888_);
lean_ctor_set(v___x_890_, 3, v___x_889_);
v___x_891_ = lean_unsigned_to_nat(10u);
v___x_892_ = lean_mk_empty_array_with_capacity(v___x_891_);
v___x_893_ = lean_array_push(v___x_892_, v___x_824_);
v___x_894_ = lean_array_push(v___x_893_, v___x_829_);
v___x_895_ = lean_array_push(v___x_894_, v___x_834_);
v___x_896_ = lean_array_push(v___x_895_, v___x_860_);
v___x_897_ = lean_array_push(v___x_896_, v___x_865_);
v___x_898_ = lean_array_push(v___x_897_, v___x_870_);
v___x_899_ = lean_array_push(v___x_898_, v___x_875_);
v___x_900_ = lean_array_push(v___x_899_, v___x_880_);
v___x_901_ = lean_array_push(v___x_900_, v___x_885_);
v___x_902_ = lean_array_push(v___x_901_, v___x_890_);
v___x_903_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_903_, 0, v___x_812_);
lean_ctor_set(v___x_903_, 1, v___x_819_);
lean_ctor_set(v___x_903_, 2, v___x_902_);
v___x_904_ = l_Lean_Syntax_node2(v___x_812_, v___x_813_, v___x_818_, v___x_903_);
v___x_905_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_905_, 0, v___x_904_);
lean_ctor_set(v___x_905_, 1, v_a_802_);
return v___x_905_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1___boxed(lean_object* v_x_906_, lean_object* v_a_907_, lean_object* v_a_908_){
_start:
{
lean_object* v_res_909_; 
v_res_909_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termMO__1(v_x_906_, v_a_907_, v_a_908_);
lean_dec_ref(v_a_907_);
return v_res_909_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muMo__1(lean_object* v_x_910_, lean_object* v_a_911_, lean_object* v_a_912_){
_start:
{
lean_object* v___x_913_; uint8_t v___x_914_; 
v___x_913_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
lean_inc(v_x_910_);
v___x_914_ = l_Lean_Syntax_isOfKind(v_x_910_, v___x_913_);
if (v___x_914_ == 0)
{
lean_object* v___x_915_; lean_object* v___x_916_; 
lean_dec(v_x_910_);
v___x_915_ = lean_box(0);
v___x_916_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_916_, 0, v___x_915_);
lean_ctor_set(v___x_916_, 1, v_a_912_);
return v___x_916_;
}
else
{
lean_object* v___x_917_; lean_object* v___x_918_; lean_object* v___x_919_; uint8_t v___x_920_; 
v___x_917_ = lean_unsigned_to_nat(0u);
v___x_918_ = l_Lean_Syntax_getArg(v_x_910_, v___x_917_);
v___x_919_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__1));
lean_inc(v___x_918_);
v___x_920_ = l_Lean_Syntax_isOfKind(v___x_918_, v___x_919_);
if (v___x_920_ == 0)
{
lean_object* v___x_921_; lean_object* v___x_922_; 
lean_dec(v___x_918_);
lean_dec(v_x_910_);
v___x_921_ = lean_box(0);
v___x_922_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_922_, 0, v___x_921_);
lean_ctor_set(v___x_922_, 1, v_a_912_);
return v___x_922_;
}
else
{
lean_object* v___x_923_; lean_object* v___x_924_; lean_object* v___x_925_; uint8_t v___x_926_; 
v___x_923_ = lean_unsigned_to_nat(1u);
v___x_924_ = l_Lean_Syntax_getArg(v_x_910_, v___x_923_);
lean_dec(v_x_910_);
v___x_925_ = lean_unsigned_to_nat(10u);
lean_inc(v___x_924_);
v___x_926_ = l_Lean_Syntax_matchesNull(v___x_924_, v___x_925_);
if (v___x_926_ == 0)
{
lean_object* v___x_927_; lean_object* v___x_928_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_927_ = lean_box(0);
v___x_928_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_928_, 0, v___x_927_);
lean_ctor_set(v___x_928_, 1, v_a_912_);
return v___x_928_;
}
else
{
lean_object* v___x_929_; lean_object* v___x_930_; uint8_t v___x_931_; 
v___x_929_ = l_Lean_Syntax_getArg(v___x_924_, v___x_917_);
v___x_930_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_931_ = l_Lean_Syntax_matchesIdent(v___x_929_, v___x_930_);
lean_dec(v___x_929_);
if (v___x_931_ == 0)
{
lean_object* v___x_932_; lean_object* v___x_933_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_932_ = lean_box(0);
v___x_933_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_933_, 0, v___x_932_);
lean_ctor_set(v___x_933_, 1, v_a_912_);
return v___x_933_;
}
else
{
lean_object* v___x_934_; lean_object* v___x_935_; uint8_t v___x_936_; 
v___x_934_ = l_Lean_Syntax_getArg(v___x_924_, v___x_923_);
v___x_935_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_936_ = l_Lean_Syntax_matchesIdent(v___x_934_, v___x_935_);
lean_dec(v___x_934_);
if (v___x_936_ == 0)
{
lean_object* v___x_937_; lean_object* v___x_938_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_937_ = lean_box(0);
v___x_938_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_938_, 0, v___x_937_);
lean_ctor_set(v___x_938_, 1, v_a_912_);
return v___x_938_;
}
else
{
lean_object* v___x_939_; lean_object* v___x_940_; lean_object* v___x_941_; uint8_t v___x_942_; 
v___x_939_ = lean_unsigned_to_nat(2u);
v___x_940_ = l_Lean_Syntax_getArg(v___x_924_, v___x_939_);
v___x_941_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_942_ = l_Lean_Syntax_matchesIdent(v___x_940_, v___x_941_);
lean_dec(v___x_940_);
if (v___x_942_ == 0)
{
lean_object* v___x_943_; lean_object* v___x_944_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_943_ = lean_box(0);
v___x_944_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_944_, 0, v___x_943_);
lean_ctor_set(v___x_944_, 1, v_a_912_);
return v___x_944_;
}
else
{
lean_object* v___x_945_; lean_object* v___x_946_; uint8_t v___x_947_; 
v___x_945_ = lean_unsigned_to_nat(3u);
v___x_946_ = l_Lean_Syntax_getArg(v___x_924_, v___x_945_);
lean_inc(v___x_946_);
v___x_947_ = l_Lean_Syntax_isOfKind(v___x_946_, v___x_913_);
if (v___x_947_ == 0)
{
lean_object* v___x_948_; lean_object* v___x_949_; 
lean_dec(v___x_946_);
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_948_ = lean_box(0);
v___x_949_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_949_, 0, v___x_948_);
lean_ctor_set(v___x_949_, 1, v_a_912_);
return v___x_949_;
}
else
{
lean_object* v___x_950_; lean_object* v___x_951_; uint8_t v___x_952_; 
v___x_950_ = l_Lean_Syntax_getArg(v___x_946_, v___x_917_);
v___x_951_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83));
v___x_952_ = l_Lean_Syntax_matchesIdent(v___x_950_, v___x_951_);
lean_dec(v___x_950_);
if (v___x_952_ == 0)
{
lean_object* v___x_953_; lean_object* v___x_954_; 
lean_dec(v___x_946_);
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_953_ = lean_box(0);
v___x_954_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_954_, 0, v___x_953_);
lean_ctor_set(v___x_954_, 1, v_a_912_);
return v___x_954_;
}
else
{
lean_object* v___x_955_; uint8_t v___x_956_; 
v___x_955_ = l_Lean_Syntax_getArg(v___x_946_, v___x_923_);
lean_dec(v___x_946_);
lean_inc(v___x_955_);
v___x_956_ = l_Lean_Syntax_matchesNull(v___x_955_, v___x_923_);
if (v___x_956_ == 0)
{
lean_object* v___x_957_; lean_object* v___x_958_; 
lean_dec(v___x_955_);
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_957_ = lean_box(0);
v___x_958_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_958_, 0, v___x_957_);
lean_ctor_set(v___x_958_, 1, v_a_912_);
return v___x_958_;
}
else
{
lean_object* v___x_959_; lean_object* v___x_960_; uint8_t v___x_961_; 
v___x_959_ = l_Lean_Syntax_getArg(v___x_955_, v___x_917_);
lean_dec(v___x_955_);
v___x_960_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_961_ = l_Lean_Syntax_matchesIdent(v___x_959_, v___x_960_);
lean_dec(v___x_959_);
if (v___x_961_ == 0)
{
lean_object* v___x_962_; lean_object* v___x_963_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_962_ = lean_box(0);
v___x_963_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_963_, 0, v___x_962_);
lean_ctor_set(v___x_963_, 1, v_a_912_);
return v___x_963_;
}
else
{
lean_object* v___x_964_; lean_object* v___x_965_; lean_object* v___x_966_; uint8_t v___x_967_; 
v___x_964_ = lean_unsigned_to_nat(4u);
v___x_965_ = l_Lean_Syntax_getArg(v___x_924_, v___x_964_);
v___x_966_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106));
v___x_967_ = l_Lean_Syntax_matchesIdent(v___x_965_, v___x_966_);
lean_dec(v___x_965_);
if (v___x_967_ == 0)
{
lean_object* v___x_968_; lean_object* v___x_969_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_968_ = lean_box(0);
v___x_969_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_969_, 0, v___x_968_);
lean_ctor_set(v___x_969_, 1, v_a_912_);
return v___x_969_;
}
else
{
lean_object* v___x_970_; lean_object* v___x_971_; lean_object* v___x_972_; uint8_t v___x_973_; 
v___x_970_ = lean_unsigned_to_nat(5u);
v___x_971_ = l_Lean_Syntax_getArg(v___x_924_, v___x_970_);
v___x_972_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121));
v___x_973_ = l_Lean_Syntax_matchesIdent(v___x_971_, v___x_972_);
lean_dec(v___x_971_);
if (v___x_973_ == 0)
{
lean_object* v___x_974_; lean_object* v___x_975_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_974_ = lean_box(0);
v___x_975_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_975_, 0, v___x_974_);
lean_ctor_set(v___x_975_, 1, v_a_912_);
return v___x_975_;
}
else
{
lean_object* v___x_976_; lean_object* v___x_977_; lean_object* v___x_978_; uint8_t v___x_979_; 
v___x_976_ = lean_unsigned_to_nat(6u);
v___x_977_ = l_Lean_Syntax_getArg(v___x_924_, v___x_976_);
v___x_978_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136));
v___x_979_ = l_Lean_Syntax_matchesIdent(v___x_977_, v___x_978_);
lean_dec(v___x_977_);
if (v___x_979_ == 0)
{
lean_object* v___x_980_; lean_object* v___x_981_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_980_ = lean_box(0);
v___x_981_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_981_, 0, v___x_980_);
lean_ctor_set(v___x_981_, 1, v_a_912_);
return v___x_981_;
}
else
{
lean_object* v___x_982_; lean_object* v___x_983_; lean_object* v___x_984_; uint8_t v___x_985_; 
v___x_982_ = lean_unsigned_to_nat(7u);
v___x_983_ = l_Lean_Syntax_getArg(v___x_924_, v___x_982_);
v___x_984_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151));
v___x_985_ = l_Lean_Syntax_matchesIdent(v___x_983_, v___x_984_);
lean_dec(v___x_983_);
if (v___x_985_ == 0)
{
lean_object* v___x_986_; lean_object* v___x_987_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_986_ = lean_box(0);
v___x_987_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_987_, 0, v___x_986_);
lean_ctor_set(v___x_987_, 1, v_a_912_);
return v___x_987_;
}
else
{
lean_object* v___x_988_; lean_object* v___x_989_; lean_object* v___x_990_; uint8_t v___x_991_; 
v___x_988_ = lean_unsigned_to_nat(8u);
v___x_989_ = l_Lean_Syntax_getArg(v___x_924_, v___x_988_);
v___x_990_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166));
v___x_991_ = l_Lean_Syntax_matchesIdent(v___x_989_, v___x_990_);
lean_dec(v___x_989_);
if (v___x_991_ == 0)
{
lean_object* v___x_992_; lean_object* v___x_993_; 
lean_dec(v___x_924_);
lean_dec(v___x_918_);
v___x_992_ = lean_box(0);
v___x_993_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_993_, 0, v___x_992_);
lean_ctor_set(v___x_993_, 1, v_a_912_);
return v___x_993_;
}
else
{
lean_object* v___x_994_; lean_object* v___x_995_; lean_object* v___x_996_; uint8_t v___x_997_; 
v___x_994_ = lean_unsigned_to_nat(9u);
v___x_995_ = l_Lean_Syntax_getArg(v___x_924_, v___x_994_);
lean_dec(v___x_924_);
v___x_996_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__181));
v___x_997_ = l_Lean_Syntax_matchesIdent(v___x_995_, v___x_996_);
lean_dec(v___x_995_);
if (v___x_997_ == 0)
{
lean_object* v___x_998_; lean_object* v___x_999_; 
lean_dec(v___x_918_);
v___x_998_ = lean_box(0);
v___x_999_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_999_, 0, v___x_998_);
lean_ctor_set(v___x_999_, 1, v_a_912_);
return v___x_999_;
}
else
{
lean_object* v_ref_1000_; uint8_t v___x_1001_; lean_object* v___x_1002_; lean_object* v___x_1003_; lean_object* v___x_1004_; lean_object* v___x_1005_; lean_object* v___x_1006_; lean_object* v___x_1007_; 
v_ref_1000_ = l_Lean_replaceRef(v___x_918_, v_a_911_);
lean_dec(v___x_918_);
v___x_1001_ = 0;
v___x_1002_ = l_Lean_SourceInfo_fromRef(v_ref_1000_, v___x_1001_);
lean_dec(v_ref_1000_);
v___x_1003_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1));
v___x_1004_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__2));
lean_inc(v___x_1002_);
v___x_1005_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1005_, 0, v___x_1002_);
lean_ctor_set(v___x_1005_, 1, v___x_1004_);
v___x_1006_ = l_Lean_Syntax_node1(v___x_1002_, v___x_1003_, v___x_1005_);
v___x_1007_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1007_, 0, v___x_1006_);
lean_ctor_set(v___x_1007_, 1, v_a_912_);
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
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muMo__1___boxed(lean_object* v_x_1008_, lean_object* v_a_1009_, lean_object* v_a_1010_){
_start:
{
lean_object* v_res_1011_; 
v_res_1011_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muMo__1(v_x_1008_, v_a_1009_, v_a_1010_);
lean_dec(v_a_1009_);
return v_res_1011_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__1(void){
_start:
{
lean_object* v___x_1042_; lean_object* v___x_1043_; 
v___x_1042_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__0));
v___x_1043_ = l_String_toRawSubstring_x27(v___x_1042_);
return v___x_1043_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1(lean_object* v_x_1063_, lean_object* v_a_1064_, lean_object* v_a_1065_){
_start:
{
lean_object* v___x_1066_; lean_object* v___x_1067_; uint8_t v___x_1068_; 
v___x_1066_ = lean_box(0);
v___x_1067_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termXX_____00__closed__1));
lean_inc(v_x_1063_);
v___x_1068_ = l_Lean_Syntax_isOfKind(v_x_1063_, v___x_1067_);
if (v___x_1068_ == 0)
{
lean_object* v___x_1069_; lean_object* v___x_1070_; 
lean_dec(v_x_1063_);
v___x_1069_ = lean_box(1);
v___x_1070_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1070_, 0, v___x_1069_);
lean_ctor_set(v___x_1070_, 1, v_a_1065_);
return v___x_1070_;
}
else
{
lean_object* v_quotContext_1071_; lean_object* v_currMacroScope_1072_; lean_object* v_ref_1073_; lean_object* v___x_1074_; lean_object* v___x_1075_; lean_object* v___x_1076_; lean_object* v___x_1077_; uint8_t v___x_1078_; lean_object* v___x_1079_; lean_object* v___x_1080_; lean_object* v___x_1081_; lean_object* v___x_1082_; lean_object* v___x_1083_; lean_object* v___x_1084_; lean_object* v___x_1085_; lean_object* v___x_1086_; lean_object* v___x_1087_; lean_object* v___x_1088_; lean_object* v___x_1089_; lean_object* v___x_1090_; lean_object* v___x_1091_; lean_object* v___x_1092_; lean_object* v___x_1093_; lean_object* v___x_1094_; lean_object* v___x_1095_; lean_object* v___x_1096_; lean_object* v___x_1097_; lean_object* v___x_1098_; lean_object* v___x_1099_; lean_object* v___x_1100_; lean_object* v___x_1101_; lean_object* v___x_1102_; lean_object* v___x_1103_; lean_object* v___x_1104_; lean_object* v___x_1105_; lean_object* v___x_1106_; lean_object* v___x_1107_; lean_object* v___x_1108_; lean_object* v___x_1109_; lean_object* v___x_1110_; lean_object* v___x_1111_; lean_object* v___x_1112_; lean_object* v___x_1113_; lean_object* v___x_1114_; lean_object* v___x_1115_; lean_object* v___x_1116_; lean_object* v___x_1117_; lean_object* v___x_1118_; lean_object* v___x_1119_; lean_object* v___x_1120_; lean_object* v___x_1121_; lean_object* v___x_1122_; lean_object* v___x_1123_; lean_object* v___x_1124_; lean_object* v___x_1125_; lean_object* v___x_1126_; lean_object* v___x_1127_; lean_object* v___x_1128_; lean_object* v___x_1129_; lean_object* v___x_1130_; lean_object* v___x_1131_; lean_object* v___x_1132_; lean_object* v___x_1133_; lean_object* v___x_1134_; lean_object* v___x_1135_; lean_object* v___x_1136_; lean_object* v___x_1137_; lean_object* v___x_1138_; lean_object* v___x_1139_; lean_object* v___x_1140_; lean_object* v___x_1141_; lean_object* v___x_1142_; lean_object* v___x_1143_; lean_object* v___x_1144_; lean_object* v___x_1145_; lean_object* v___x_1146_; lean_object* v___x_1147_; lean_object* v___x_1148_; lean_object* v___x_1149_; lean_object* v___x_1150_; lean_object* v___x_1151_; lean_object* v___x_1152_; lean_object* v___x_1153_; lean_object* v___x_1154_; lean_object* v___x_1155_; lean_object* v___x_1156_; lean_object* v___x_1157_; lean_object* v___x_1158_; lean_object* v___x_1159_; lean_object* v___x_1160_; lean_object* v___x_1161_; lean_object* v___x_1162_; lean_object* v___x_1163_; lean_object* v___x_1164_; lean_object* v___x_1165_; lean_object* v___x_1166_; lean_object* v___x_1167_; lean_object* v___x_1168_; lean_object* v___x_1169_; lean_object* v___x_1170_; lean_object* v___x_1171_; lean_object* v___x_1172_; lean_object* v___x_1173_; lean_object* v___x_1174_; lean_object* v___x_1175_; lean_object* v___x_1176_; lean_object* v___x_1177_; 
v_quotContext_1071_ = lean_ctor_get(v_a_1064_, 1);
v_currMacroScope_1072_ = lean_ctor_get(v_a_1064_, 2);
v_ref_1073_ = lean_ctor_get(v_a_1064_, 5);
v___x_1074_ = lean_unsigned_to_nat(1u);
v___x_1075_ = l_Lean_Syntax_getArg(v_x_1063_, v___x_1074_);
v___x_1076_ = lean_unsigned_to_nat(2u);
v___x_1077_ = l_Lean_Syntax_getArg(v_x_1063_, v___x_1076_);
lean_dec(v_x_1063_);
v___x_1078_ = 0;
v___x_1079_ = l_Lean_SourceInfo_fromRef(v_ref_1073_, v___x_1078_);
v___x_1080_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
v___x_1081_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105);
v___x_1082_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106));
lean_inc_n(v_currMacroScope_1072_, 11);
lean_inc_n(v_quotContext_1071_, 11);
v___x_1083_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1082_, v_currMacroScope_1072_);
v___x_1084_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118);
lean_inc_n(v___x_1079_, 29);
v___x_1085_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1085_, 0, v___x_1079_);
lean_ctor_set(v___x_1085_, 1, v___x_1081_);
lean_ctor_set(v___x_1085_, 2, v___x_1083_);
lean_ctor_set(v___x_1085_, 3, v___x_1084_);
v___x_1086_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__12));
v___x_1087_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62));
v___x_1088_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64));
v___x_1089_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__65));
v___x_1090_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1090_, 0, v___x_1079_);
lean_ctor_set(v___x_1090_, 1, v___x_1089_);
v___x_1091_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__67));
v___x_1092_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69);
v___x_1093_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1066_, v_currMacroScope_1072_);
v___x_1094_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__80));
v___x_1095_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1095_, 0, v___x_1079_);
lean_ctor_set(v___x_1095_, 1, v___x_1092_);
lean_ctor_set(v___x_1095_, 2, v___x_1093_);
lean_ctor_set(v___x_1095_, 3, v___x_1094_);
v___x_1096_ = l_Lean_Syntax_node1(v___x_1079_, v___x_1091_, v___x_1095_);
v___x_1097_ = l_Lean_Syntax_node2(v___x_1079_, v___x_1088_, v___x_1090_, v___x_1096_);
v___x_1098_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__1);
v___x_1099_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__2));
v___x_1100_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1099_, v_currMacroScope_1072_);
v___x_1101_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___closed__7));
v___x_1102_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1102_, 0, v___x_1079_);
lean_ctor_set(v___x_1102_, 1, v___x_1098_);
lean_ctor_set(v___x_1102_, 2, v___x_1100_);
lean_ctor_set(v___x_1102_, 3, v___x_1101_);
v___x_1103_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14);
v___x_1104_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_1105_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1104_, v_currMacroScope_1072_);
v___x_1106_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30);
v___x_1107_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1107_, 0, v___x_1079_);
lean_ctor_set(v___x_1107_, 1, v___x_1103_);
lean_ctor_set(v___x_1107_, 2, v___x_1105_);
lean_ctor_set(v___x_1107_, 3, v___x_1106_);
v___x_1108_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32);
v___x_1109_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_1110_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1109_, v_currMacroScope_1072_);
v___x_1111_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45);
v___x_1112_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1112_, 0, v___x_1079_);
lean_ctor_set(v___x_1112_, 1, v___x_1108_);
lean_ctor_set(v___x_1112_, 2, v___x_1110_);
lean_ctor_set(v___x_1112_, 3, v___x_1111_);
v___x_1113_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47);
v___x_1114_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_1115_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1114_, v_currMacroScope_1072_);
v___x_1116_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60);
v___x_1117_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1117_, 0, v___x_1079_);
lean_ctor_set(v___x_1117_, 1, v___x_1113_);
lean_ctor_set(v___x_1117_, 2, v___x_1115_);
lean_ctor_set(v___x_1117_, 3, v___x_1116_);
v___x_1118_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82);
v___x_1119_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83));
v___x_1120_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1119_, v_currMacroScope_1072_);
v___x_1121_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__87));
v___x_1122_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1122_, 0, v___x_1079_);
lean_ctor_set(v___x_1122_, 1, v___x_1118_);
lean_ctor_set(v___x_1122_, 2, v___x_1120_);
lean_ctor_set(v___x_1122_, 3, v___x_1121_);
v___x_1123_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89);
v___x_1124_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_1125_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1124_, v_currMacroScope_1072_);
v___x_1126_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102);
v___x_1127_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1127_, 0, v___x_1079_);
lean_ctor_set(v___x_1127_, 1, v___x_1123_);
lean_ctor_set(v___x_1127_, 2, v___x_1125_);
lean_ctor_set(v___x_1127_, 3, v___x_1126_);
v___x_1128_ = l_Lean_Syntax_node1(v___x_1079_, v___x_1086_, v___x_1127_);
v___x_1129_ = l_Lean_Syntax_node2(v___x_1079_, v___x_1080_, v___x_1122_, v___x_1128_);
v___x_1130_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__103));
v___x_1131_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1131_, 0, v___x_1079_);
lean_ctor_set(v___x_1131_, 1, v___x_1130_);
lean_inc_ref_n(v___x_1131_, 2);
lean_inc_n(v___x_1097_, 2);
v___x_1132_ = l_Lean_Syntax_node3(v___x_1079_, v___x_1087_, v___x_1097_, v___x_1129_, v___x_1131_);
v___x_1133_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120);
v___x_1134_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121));
v___x_1135_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1134_, v_currMacroScope_1072_);
v___x_1136_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133);
v___x_1137_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1137_, 0, v___x_1079_);
lean_ctor_set(v___x_1137_, 1, v___x_1133_);
lean_ctor_set(v___x_1137_, 2, v___x_1135_);
lean_ctor_set(v___x_1137_, 3, v___x_1136_);
v___x_1138_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150);
v___x_1139_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151));
v___x_1140_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1139_, v_currMacroScope_1072_);
v___x_1141_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163);
v___x_1142_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1142_, 0, v___x_1079_);
lean_ctor_set(v___x_1142_, 1, v___x_1138_);
lean_ctor_set(v___x_1142_, 2, v___x_1140_);
lean_ctor_set(v___x_1142_, 3, v___x_1141_);
v___x_1143_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165);
v___x_1144_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166));
v___x_1145_ = l_Lean_addMacroScope(v_quotContext_1071_, v___x_1144_, v_currMacroScope_1072_);
v___x_1146_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178);
v___x_1147_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1147_, 0, v___x_1079_);
lean_ctor_set(v___x_1147_, 1, v___x_1143_);
lean_ctor_set(v___x_1147_, 2, v___x_1145_);
lean_ctor_set(v___x_1147_, 3, v___x_1146_);
v___x_1148_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__18));
v___x_1149_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__19));
v___x_1150_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1150_, 0, v___x_1079_);
lean_ctor_set(v___x_1150_, 1, v___x_1149_);
v___x_1151_ = l_Lean_Syntax_node1(v___x_1079_, v___x_1148_, v___x_1150_);
v___x_1152_ = l_Lean_Syntax_node1(v___x_1079_, v___x_1086_, v___x_1077_);
v___x_1153_ = l_Lean_Syntax_node2(v___x_1079_, v___x_1080_, v___x_1151_, v___x_1152_);
v___x_1154_ = l_Lean_Syntax_node3(v___x_1079_, v___x_1087_, v___x_1097_, v___x_1153_, v___x_1131_);
v___x_1155_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1));
v___x_1156_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__2));
v___x_1157_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1157_, 0, v___x_1079_);
lean_ctor_set(v___x_1157_, 1, v___x_1156_);
v___x_1158_ = l_Lean_Syntax_node1(v___x_1079_, v___x_1155_, v___x_1157_);
v___x_1159_ = lean_unsigned_to_nat(11u);
v___x_1160_ = lean_mk_empty_array_with_capacity(v___x_1159_);
v___x_1161_ = lean_array_push(v___x_1160_, v___x_1107_);
v___x_1162_ = lean_array_push(v___x_1161_, v___x_1112_);
v___x_1163_ = lean_array_push(v___x_1162_, v___x_1117_);
v___x_1164_ = lean_array_push(v___x_1163_, v___x_1132_);
lean_inc_ref(v___x_1085_);
v___x_1165_ = lean_array_push(v___x_1164_, v___x_1085_);
v___x_1166_ = lean_array_push(v___x_1165_, v___x_1137_);
v___x_1167_ = lean_array_push(v___x_1166_, v___x_1142_);
v___x_1168_ = lean_array_push(v___x_1167_, v___x_1147_);
v___x_1169_ = lean_array_push(v___x_1168_, v___x_1154_);
v___x_1170_ = lean_array_push(v___x_1169_, v___x_1158_);
v___x_1171_ = lean_array_push(v___x_1170_, v___x_1075_);
v___x_1172_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1172_, 0, v___x_1079_);
lean_ctor_set(v___x_1172_, 1, v___x_1086_);
lean_ctor_set(v___x_1172_, 2, v___x_1171_);
v___x_1173_ = l_Lean_Syntax_node2(v___x_1079_, v___x_1080_, v___x_1102_, v___x_1172_);
v___x_1174_ = l_Lean_Syntax_node3(v___x_1079_, v___x_1087_, v___x_1097_, v___x_1173_, v___x_1131_);
v___x_1175_ = l_Lean_Syntax_node1(v___x_1079_, v___x_1086_, v___x_1174_);
v___x_1176_ = l_Lean_Syntax_node2(v___x_1079_, v___x_1080_, v___x_1085_, v___x_1175_);
v___x_1177_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1177_, 0, v___x_1176_);
lean_ctor_set(v___x_1177_, 1, v_a_1065_);
return v___x_1177_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1___boxed(lean_object* v_x_1178_, lean_object* v_a_1179_, lean_object* v_a_1180_){
_start:
{
lean_object* v_res_1181_; 
v_res_1181_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termXX______1(v_x_1178_, v_a_1179_, v_a_1180_);
lean_dec_ref(v_a_1179_);
return v_res_1181_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__1(void){
_start:
{
lean_object* v___x_1203_; lean_object* v___x_1204_; 
v___x_1203_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__0));
v___x_1204_ = l_String_toRawSubstring_x27(v___x_1203_);
return v___x_1204_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1(lean_object* v_x_1219_, lean_object* v_a_1220_, lean_object* v_a_1221_){
_start:
{
lean_object* v___x_1222_; lean_object* v___x_1223_; uint8_t v___x_1224_; 
v___x_1222_ = lean_box(0);
v___x_1223_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__1));
lean_inc(v_x_1219_);
v___x_1224_ = l_Lean_Syntax_isOfKind(v_x_1219_, v___x_1223_);
if (v___x_1224_ == 0)
{
lean_object* v___x_1225_; lean_object* v___x_1226_; 
lean_dec(v_x_1219_);
v___x_1225_ = lean_box(1);
v___x_1226_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1226_, 0, v___x_1225_);
lean_ctor_set(v___x_1226_, 1, v_a_1221_);
return v___x_1226_;
}
else
{
lean_object* v_quotContext_1227_; lean_object* v_currMacroScope_1228_; lean_object* v_ref_1229_; lean_object* v___x_1230_; lean_object* v___x_1231_; lean_object* v___x_1232_; lean_object* v___x_1233_; uint8_t v___x_1234_; lean_object* v___x_1235_; lean_object* v___x_1236_; lean_object* v___x_1237_; lean_object* v___x_1238_; lean_object* v___x_1239_; lean_object* v___x_1240_; lean_object* v___x_1241_; lean_object* v___x_1242_; lean_object* v___x_1243_; lean_object* v___x_1244_; lean_object* v___x_1245_; lean_object* v___x_1246_; lean_object* v___x_1247_; lean_object* v___x_1248_; lean_object* v___x_1249_; lean_object* v___x_1250_; lean_object* v___x_1251_; lean_object* v___x_1252_; lean_object* v___x_1253_; lean_object* v___x_1254_; lean_object* v___x_1255_; lean_object* v___x_1256_; lean_object* v___x_1257_; lean_object* v___x_1258_; lean_object* v___x_1259_; lean_object* v___x_1260_; lean_object* v___x_1261_; lean_object* v___x_1262_; lean_object* v___x_1263_; lean_object* v___x_1264_; lean_object* v___x_1265_; lean_object* v___x_1266_; lean_object* v___x_1267_; lean_object* v___x_1268_; lean_object* v___x_1269_; lean_object* v___x_1270_; lean_object* v___x_1271_; lean_object* v___x_1272_; lean_object* v___x_1273_; lean_object* v___x_1274_; lean_object* v___x_1275_; lean_object* v___x_1276_; lean_object* v___x_1277_; lean_object* v___x_1278_; lean_object* v___x_1279_; lean_object* v___x_1280_; lean_object* v___x_1281_; lean_object* v___x_1282_; lean_object* v___x_1283_; lean_object* v___x_1284_; lean_object* v___x_1285_; lean_object* v___x_1286_; lean_object* v___x_1287_; lean_object* v___x_1288_; lean_object* v___x_1289_; lean_object* v___x_1290_; lean_object* v___x_1291_; lean_object* v___x_1292_; lean_object* v___x_1293_; lean_object* v___x_1294_; lean_object* v___x_1295_; lean_object* v___x_1296_; lean_object* v___x_1297_; lean_object* v___x_1298_; lean_object* v___x_1299_; lean_object* v___x_1300_; lean_object* v___x_1301_; lean_object* v___x_1302_; lean_object* v___x_1303_; lean_object* v___x_1304_; lean_object* v___x_1305_; lean_object* v___x_1306_; lean_object* v___x_1307_; lean_object* v___x_1308_; lean_object* v___x_1309_; lean_object* v___x_1310_; lean_object* v___x_1311_; lean_object* v___x_1312_; lean_object* v___x_1313_; lean_object* v___x_1314_; lean_object* v___x_1315_; lean_object* v___x_1316_; lean_object* v___x_1317_; lean_object* v___x_1318_; lean_object* v___x_1319_; lean_object* v___x_1320_; lean_object* v___x_1321_; lean_object* v___x_1322_; lean_object* v___x_1323_; lean_object* v___x_1324_; lean_object* v___x_1325_; lean_object* v___x_1326_; lean_object* v___x_1327_; lean_object* v___x_1328_; lean_object* v___x_1329_; lean_object* v___x_1330_; lean_object* v___x_1331_; lean_object* v___x_1332_; lean_object* v___x_1333_; lean_object* v___x_1334_; lean_object* v___x_1335_; lean_object* v___x_1336_; 
v_quotContext_1227_ = lean_ctor_get(v_a_1220_, 1);
v_currMacroScope_1228_ = lean_ctor_get(v_a_1220_, 2);
v_ref_1229_ = lean_ctor_get(v_a_1220_, 5);
v___x_1230_ = lean_unsigned_to_nat(1u);
v___x_1231_ = l_Lean_Syntax_getArg(v_x_1219_, v___x_1230_);
v___x_1232_ = lean_unsigned_to_nat(2u);
v___x_1233_ = l_Lean_Syntax_getArg(v_x_1219_, v___x_1232_);
lean_dec(v_x_1219_);
v___x_1234_ = 0;
v___x_1235_ = l_Lean_SourceInfo_fromRef(v_ref_1229_, v___x_1234_);
v___x_1236_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
v___x_1237_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__1);
v___x_1238_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__2));
lean_inc_n(v_currMacroScope_1228_, 12);
lean_inc_n(v_quotContext_1227_, 12);
v___x_1239_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1238_, v_currMacroScope_1228_);
v___x_1240_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___closed__5));
lean_inc_n(v___x_1235_, 27);
v___x_1241_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1241_, 0, v___x_1235_);
lean_ctor_set(v___x_1241_, 1, v___x_1237_);
lean_ctor_set(v___x_1241_, 2, v___x_1239_);
lean_ctor_set(v___x_1241_, 3, v___x_1240_);
v___x_1242_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__12));
v___x_1243_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14);
v___x_1244_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_1245_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1244_, v_currMacroScope_1228_);
v___x_1246_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30);
v___x_1247_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1247_, 0, v___x_1235_);
lean_ctor_set(v___x_1247_, 1, v___x_1243_);
lean_ctor_set(v___x_1247_, 2, v___x_1245_);
lean_ctor_set(v___x_1247_, 3, v___x_1246_);
v___x_1248_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32);
v___x_1249_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_1250_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1249_, v_currMacroScope_1228_);
v___x_1251_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45);
v___x_1252_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1252_, 0, v___x_1235_);
lean_ctor_set(v___x_1252_, 1, v___x_1248_);
lean_ctor_set(v___x_1252_, 2, v___x_1250_);
lean_ctor_set(v___x_1252_, 3, v___x_1251_);
v___x_1253_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47);
v___x_1254_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_1255_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1254_, v_currMacroScope_1228_);
v___x_1256_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60);
v___x_1257_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1257_, 0, v___x_1235_);
lean_ctor_set(v___x_1257_, 1, v___x_1253_);
lean_ctor_set(v___x_1257_, 2, v___x_1255_);
lean_ctor_set(v___x_1257_, 3, v___x_1256_);
v___x_1258_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62));
v___x_1259_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64));
v___x_1260_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__65));
v___x_1261_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1261_, 0, v___x_1235_);
lean_ctor_set(v___x_1261_, 1, v___x_1260_);
v___x_1262_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__67));
v___x_1263_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69);
v___x_1264_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1222_, v_currMacroScope_1228_);
v___x_1265_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__80));
v___x_1266_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1266_, 0, v___x_1235_);
lean_ctor_set(v___x_1266_, 1, v___x_1263_);
lean_ctor_set(v___x_1266_, 2, v___x_1264_);
lean_ctor_set(v___x_1266_, 3, v___x_1265_);
v___x_1267_ = l_Lean_Syntax_node1(v___x_1235_, v___x_1262_, v___x_1266_);
v___x_1268_ = l_Lean_Syntax_node2(v___x_1235_, v___x_1259_, v___x_1261_, v___x_1267_);
v___x_1269_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82);
v___x_1270_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83));
v___x_1271_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1270_, v_currMacroScope_1228_);
v___x_1272_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__87));
v___x_1273_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1273_, 0, v___x_1235_);
lean_ctor_set(v___x_1273_, 1, v___x_1269_);
lean_ctor_set(v___x_1273_, 2, v___x_1271_);
lean_ctor_set(v___x_1273_, 3, v___x_1272_);
v___x_1274_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89);
v___x_1275_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_1276_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1275_, v_currMacroScope_1228_);
v___x_1277_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102);
v___x_1278_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1278_, 0, v___x_1235_);
lean_ctor_set(v___x_1278_, 1, v___x_1274_);
lean_ctor_set(v___x_1278_, 2, v___x_1276_);
lean_ctor_set(v___x_1278_, 3, v___x_1277_);
v___x_1279_ = l_Lean_Syntax_node1(v___x_1235_, v___x_1242_, v___x_1278_);
v___x_1280_ = l_Lean_Syntax_node2(v___x_1235_, v___x_1236_, v___x_1273_, v___x_1279_);
v___x_1281_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__103));
v___x_1282_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1282_, 0, v___x_1235_);
lean_ctor_set(v___x_1282_, 1, v___x_1281_);
lean_inc_ref(v___x_1282_);
lean_inc(v___x_1268_);
v___x_1283_ = l_Lean_Syntax_node3(v___x_1235_, v___x_1258_, v___x_1268_, v___x_1280_, v___x_1282_);
v___x_1284_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105);
v___x_1285_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106));
v___x_1286_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1285_, v_currMacroScope_1228_);
v___x_1287_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118);
v___x_1288_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1288_, 0, v___x_1235_);
lean_ctor_set(v___x_1288_, 1, v___x_1284_);
lean_ctor_set(v___x_1288_, 2, v___x_1286_);
lean_ctor_set(v___x_1288_, 3, v___x_1287_);
v___x_1289_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120);
v___x_1290_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121));
v___x_1291_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1290_, v_currMacroScope_1228_);
v___x_1292_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133);
v___x_1293_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1293_, 0, v___x_1235_);
lean_ctor_set(v___x_1293_, 1, v___x_1289_);
lean_ctor_set(v___x_1293_, 2, v___x_1291_);
lean_ctor_set(v___x_1293_, 3, v___x_1292_);
v___x_1294_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135);
v___x_1295_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136));
v___x_1296_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1295_, v_currMacroScope_1228_);
v___x_1297_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148);
v___x_1298_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1298_, 0, v___x_1235_);
lean_ctor_set(v___x_1298_, 1, v___x_1294_);
lean_ctor_set(v___x_1298_, 2, v___x_1296_);
lean_ctor_set(v___x_1298_, 3, v___x_1297_);
v___x_1299_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150);
v___x_1300_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151));
v___x_1301_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1300_, v_currMacroScope_1228_);
v___x_1302_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163);
v___x_1303_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1303_, 0, v___x_1235_);
lean_ctor_set(v___x_1303_, 1, v___x_1299_);
lean_ctor_set(v___x_1303_, 2, v___x_1301_);
lean_ctor_set(v___x_1303_, 3, v___x_1302_);
v___x_1304_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165);
v___x_1305_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166));
v___x_1306_ = l_Lean_addMacroScope(v_quotContext_1227_, v___x_1305_, v_currMacroScope_1228_);
v___x_1307_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178);
v___x_1308_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1308_, 0, v___x_1235_);
lean_ctor_set(v___x_1308_, 1, v___x_1304_);
lean_ctor_set(v___x_1308_, 2, v___x_1306_);
lean_ctor_set(v___x_1308_, 3, v___x_1307_);
v___x_1309_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__18));
v___x_1310_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__19));
v___x_1311_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1311_, 0, v___x_1235_);
lean_ctor_set(v___x_1311_, 1, v___x_1310_);
v___x_1312_ = l_Lean_Syntax_node1(v___x_1235_, v___x_1309_, v___x_1311_);
v___x_1313_ = l_Lean_Syntax_node1(v___x_1235_, v___x_1242_, v___x_1233_);
v___x_1314_ = l_Lean_Syntax_node2(v___x_1235_, v___x_1236_, v___x_1312_, v___x_1313_);
v___x_1315_ = l_Lean_Syntax_node3(v___x_1235_, v___x_1258_, v___x_1268_, v___x_1314_, v___x_1282_);
v___x_1316_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1));
v___x_1317_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__2));
v___x_1318_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1318_, 0, v___x_1235_);
lean_ctor_set(v___x_1318_, 1, v___x_1317_);
v___x_1319_ = l_Lean_Syntax_node1(v___x_1235_, v___x_1316_, v___x_1318_);
v___x_1320_ = lean_unsigned_to_nat(12u);
v___x_1321_ = lean_mk_empty_array_with_capacity(v___x_1320_);
v___x_1322_ = lean_array_push(v___x_1321_, v___x_1247_);
v___x_1323_ = lean_array_push(v___x_1322_, v___x_1252_);
v___x_1324_ = lean_array_push(v___x_1323_, v___x_1257_);
v___x_1325_ = lean_array_push(v___x_1324_, v___x_1283_);
v___x_1326_ = lean_array_push(v___x_1325_, v___x_1288_);
v___x_1327_ = lean_array_push(v___x_1326_, v___x_1293_);
v___x_1328_ = lean_array_push(v___x_1327_, v___x_1298_);
v___x_1329_ = lean_array_push(v___x_1328_, v___x_1303_);
v___x_1330_ = lean_array_push(v___x_1329_, v___x_1308_);
v___x_1331_ = lean_array_push(v___x_1330_, v___x_1315_);
v___x_1332_ = lean_array_push(v___x_1331_, v___x_1319_);
v___x_1333_ = lean_array_push(v___x_1332_, v___x_1231_);
v___x_1334_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1334_, 0, v___x_1235_);
lean_ctor_set(v___x_1334_, 1, v___x_1242_);
lean_ctor_set(v___x_1334_, 2, v___x_1333_);
v___x_1335_ = l_Lean_Syntax_node2(v___x_1235_, v___x_1236_, v___x_1241_, v___x_1334_);
v___x_1336_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1336_, 0, v___x_1335_);
lean_ctor_set(v___x_1336_, 1, v_a_1221_);
return v___x_1336_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1___boxed(lean_object* v_x_1337_, lean_object* v_a_1338_, lean_object* v_a_1339_){
_start:
{
lean_object* v_res_1340_; 
v_res_1340_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termDD______1(v_x_1337_, v_a_1338_, v_a_1339_);
lean_dec_ref(v_a_1338_);
return v_res_1340_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__d2B__1(lean_object* v_x_1341_, lean_object* v_a_1342_, lean_object* v_a_1343_){
_start:
{
lean_object* v___x_1344_; uint8_t v___x_1345_; 
v___x_1344_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
lean_inc(v_x_1341_);
v___x_1345_ = l_Lean_Syntax_isOfKind(v_x_1341_, v___x_1344_);
if (v___x_1345_ == 0)
{
lean_object* v___x_1346_; lean_object* v___x_1347_; 
lean_dec(v_x_1341_);
v___x_1346_ = lean_box(0);
v___x_1347_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1347_, 0, v___x_1346_);
lean_ctor_set(v___x_1347_, 1, v_a_1343_);
return v___x_1347_;
}
else
{
lean_object* v___x_1348_; lean_object* v___x_1349_; lean_object* v___x_1350_; uint8_t v___x_1351_; 
v___x_1348_ = lean_unsigned_to_nat(0u);
v___x_1349_ = l_Lean_Syntax_getArg(v_x_1341_, v___x_1348_);
v___x_1350_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__1));
lean_inc(v___x_1349_);
v___x_1351_ = l_Lean_Syntax_isOfKind(v___x_1349_, v___x_1350_);
if (v___x_1351_ == 0)
{
lean_object* v___x_1352_; lean_object* v___x_1353_; 
lean_dec(v___x_1349_);
lean_dec(v_x_1341_);
v___x_1352_ = lean_box(0);
v___x_1353_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1353_, 0, v___x_1352_);
lean_ctor_set(v___x_1353_, 1, v_a_1343_);
return v___x_1353_;
}
else
{
lean_object* v___x_1354_; lean_object* v___x_1355_; lean_object* v___x_1356_; uint8_t v___x_1357_; 
v___x_1354_ = lean_unsigned_to_nat(1u);
v___x_1355_ = l_Lean_Syntax_getArg(v_x_1341_, v___x_1354_);
lean_dec(v_x_1341_);
v___x_1356_ = lean_unsigned_to_nat(12u);
lean_inc(v___x_1355_);
v___x_1357_ = l_Lean_Syntax_matchesNull(v___x_1355_, v___x_1356_);
if (v___x_1357_ == 0)
{
lean_object* v___x_1358_; lean_object* v___x_1359_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1358_ = lean_box(0);
v___x_1359_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1359_, 0, v___x_1358_);
lean_ctor_set(v___x_1359_, 1, v_a_1343_);
return v___x_1359_;
}
else
{
lean_object* v___x_1360_; lean_object* v___x_1361_; uint8_t v___x_1362_; 
v___x_1360_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1348_);
v___x_1361_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_1362_ = l_Lean_Syntax_matchesIdent(v___x_1360_, v___x_1361_);
lean_dec(v___x_1360_);
if (v___x_1362_ == 0)
{
lean_object* v___x_1363_; lean_object* v___x_1364_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1363_ = lean_box(0);
v___x_1364_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1364_, 0, v___x_1363_);
lean_ctor_set(v___x_1364_, 1, v_a_1343_);
return v___x_1364_;
}
else
{
lean_object* v___x_1365_; lean_object* v___x_1366_; uint8_t v___x_1367_; 
v___x_1365_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1354_);
v___x_1366_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_1367_ = l_Lean_Syntax_matchesIdent(v___x_1365_, v___x_1366_);
lean_dec(v___x_1365_);
if (v___x_1367_ == 0)
{
lean_object* v___x_1368_; lean_object* v___x_1369_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1368_ = lean_box(0);
v___x_1369_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1369_, 0, v___x_1368_);
lean_ctor_set(v___x_1369_, 1, v_a_1343_);
return v___x_1369_;
}
else
{
lean_object* v___x_1370_; lean_object* v___x_1371_; lean_object* v___x_1372_; uint8_t v___x_1373_; 
v___x_1370_ = lean_unsigned_to_nat(2u);
v___x_1371_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1370_);
v___x_1372_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_1373_ = l_Lean_Syntax_matchesIdent(v___x_1371_, v___x_1372_);
lean_dec(v___x_1371_);
if (v___x_1373_ == 0)
{
lean_object* v___x_1374_; lean_object* v___x_1375_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1374_ = lean_box(0);
v___x_1375_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1375_, 0, v___x_1374_);
lean_ctor_set(v___x_1375_, 1, v_a_1343_);
return v___x_1375_;
}
else
{
lean_object* v___x_1376_; lean_object* v___x_1377_; uint8_t v___x_1378_; 
v___x_1376_ = lean_unsigned_to_nat(3u);
v___x_1377_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1376_);
lean_inc(v___x_1377_);
v___x_1378_ = l_Lean_Syntax_isOfKind(v___x_1377_, v___x_1344_);
if (v___x_1378_ == 0)
{
lean_object* v___x_1379_; lean_object* v___x_1380_; 
lean_dec(v___x_1377_);
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1379_ = lean_box(0);
v___x_1380_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1380_, 0, v___x_1379_);
lean_ctor_set(v___x_1380_, 1, v_a_1343_);
return v___x_1380_;
}
else
{
lean_object* v___x_1381_; lean_object* v___x_1382_; uint8_t v___x_1383_; 
v___x_1381_ = l_Lean_Syntax_getArg(v___x_1377_, v___x_1348_);
v___x_1382_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83));
v___x_1383_ = l_Lean_Syntax_matchesIdent(v___x_1381_, v___x_1382_);
lean_dec(v___x_1381_);
if (v___x_1383_ == 0)
{
lean_object* v___x_1384_; lean_object* v___x_1385_; 
lean_dec(v___x_1377_);
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1384_ = lean_box(0);
v___x_1385_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1385_, 0, v___x_1384_);
lean_ctor_set(v___x_1385_, 1, v_a_1343_);
return v___x_1385_;
}
else
{
lean_object* v___x_1386_; uint8_t v___x_1387_; 
v___x_1386_ = l_Lean_Syntax_getArg(v___x_1377_, v___x_1354_);
lean_dec(v___x_1377_);
lean_inc(v___x_1386_);
v___x_1387_ = l_Lean_Syntax_matchesNull(v___x_1386_, v___x_1354_);
if (v___x_1387_ == 0)
{
lean_object* v___x_1388_; lean_object* v___x_1389_; 
lean_dec(v___x_1386_);
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1388_ = lean_box(0);
v___x_1389_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1389_, 0, v___x_1388_);
lean_ctor_set(v___x_1389_, 1, v_a_1343_);
return v___x_1389_;
}
else
{
lean_object* v___x_1390_; lean_object* v___x_1391_; uint8_t v___x_1392_; 
v___x_1390_ = l_Lean_Syntax_getArg(v___x_1386_, v___x_1348_);
lean_dec(v___x_1386_);
v___x_1391_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_1392_ = l_Lean_Syntax_matchesIdent(v___x_1390_, v___x_1391_);
lean_dec(v___x_1390_);
if (v___x_1392_ == 0)
{
lean_object* v___x_1393_; lean_object* v___x_1394_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1393_ = lean_box(0);
v___x_1394_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1394_, 0, v___x_1393_);
lean_ctor_set(v___x_1394_, 1, v_a_1343_);
return v___x_1394_;
}
else
{
lean_object* v___x_1395_; lean_object* v___x_1396_; lean_object* v___x_1397_; uint8_t v___x_1398_; 
v___x_1395_ = lean_unsigned_to_nat(4u);
v___x_1396_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1395_);
v___x_1397_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106));
v___x_1398_ = l_Lean_Syntax_matchesIdent(v___x_1396_, v___x_1397_);
lean_dec(v___x_1396_);
if (v___x_1398_ == 0)
{
lean_object* v___x_1399_; lean_object* v___x_1400_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1399_ = lean_box(0);
v___x_1400_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1400_, 0, v___x_1399_);
lean_ctor_set(v___x_1400_, 1, v_a_1343_);
return v___x_1400_;
}
else
{
lean_object* v___x_1401_; lean_object* v___x_1402_; lean_object* v___x_1403_; uint8_t v___x_1404_; 
v___x_1401_ = lean_unsigned_to_nat(5u);
v___x_1402_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1401_);
v___x_1403_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121));
v___x_1404_ = l_Lean_Syntax_matchesIdent(v___x_1402_, v___x_1403_);
lean_dec(v___x_1402_);
if (v___x_1404_ == 0)
{
lean_object* v___x_1405_; lean_object* v___x_1406_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1405_ = lean_box(0);
v___x_1406_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1406_, 0, v___x_1405_);
lean_ctor_set(v___x_1406_, 1, v_a_1343_);
return v___x_1406_;
}
else
{
lean_object* v___x_1407_; lean_object* v___x_1408_; lean_object* v___x_1409_; uint8_t v___x_1410_; 
v___x_1407_ = lean_unsigned_to_nat(6u);
v___x_1408_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1407_);
v___x_1409_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136));
v___x_1410_ = l_Lean_Syntax_matchesIdent(v___x_1408_, v___x_1409_);
lean_dec(v___x_1408_);
if (v___x_1410_ == 0)
{
lean_object* v___x_1411_; lean_object* v___x_1412_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1411_ = lean_box(0);
v___x_1412_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1412_, 0, v___x_1411_);
lean_ctor_set(v___x_1412_, 1, v_a_1343_);
return v___x_1412_;
}
else
{
lean_object* v___x_1413_; lean_object* v___x_1414_; lean_object* v___x_1415_; uint8_t v___x_1416_; 
v___x_1413_ = lean_unsigned_to_nat(7u);
v___x_1414_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1413_);
v___x_1415_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151));
v___x_1416_ = l_Lean_Syntax_matchesIdent(v___x_1414_, v___x_1415_);
lean_dec(v___x_1414_);
if (v___x_1416_ == 0)
{
lean_object* v___x_1417_; lean_object* v___x_1418_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1417_ = lean_box(0);
v___x_1418_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1418_, 0, v___x_1417_);
lean_ctor_set(v___x_1418_, 1, v_a_1343_);
return v___x_1418_;
}
else
{
lean_object* v___x_1419_; lean_object* v___x_1420_; lean_object* v___x_1421_; uint8_t v___x_1422_; 
v___x_1419_ = lean_unsigned_to_nat(8u);
v___x_1420_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1419_);
v___x_1421_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166));
v___x_1422_ = l_Lean_Syntax_matchesIdent(v___x_1420_, v___x_1421_);
lean_dec(v___x_1420_);
if (v___x_1422_ == 0)
{
lean_object* v___x_1423_; lean_object* v___x_1424_; 
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1423_ = lean_box(0);
v___x_1424_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1424_, 0, v___x_1423_);
lean_ctor_set(v___x_1424_, 1, v_a_1343_);
return v___x_1424_;
}
else
{
lean_object* v___x_1425_; lean_object* v___x_1426_; uint8_t v___x_1427_; 
v___x_1425_ = lean_unsigned_to_nat(9u);
v___x_1426_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1425_);
lean_inc(v___x_1426_);
v___x_1427_ = l_Lean_Syntax_isOfKind(v___x_1426_, v___x_1344_);
if (v___x_1427_ == 0)
{
lean_object* v___x_1428_; lean_object* v___x_1429_; 
lean_dec(v___x_1426_);
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1428_ = lean_box(0);
v___x_1429_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1429_, 0, v___x_1428_);
lean_ctor_set(v___x_1429_, 1, v_a_1343_);
return v___x_1429_;
}
else
{
lean_object* v___x_1430_; lean_object* v___x_1431_; uint8_t v___x_1432_; 
v___x_1430_ = l_Lean_Syntax_getArg(v___x_1426_, v___x_1348_);
v___x_1431_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termRW___closed__18));
v___x_1432_ = l_Lean_Syntax_isOfKind(v___x_1430_, v___x_1431_);
if (v___x_1432_ == 0)
{
lean_object* v___x_1433_; lean_object* v___x_1434_; 
lean_dec(v___x_1426_);
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1433_ = lean_box(0);
v___x_1434_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1434_, 0, v___x_1433_);
lean_ctor_set(v___x_1434_, 1, v_a_1343_);
return v___x_1434_;
}
else
{
lean_object* v___x_1435_; uint8_t v___x_1436_; 
v___x_1435_ = l_Lean_Syntax_getArg(v___x_1426_, v___x_1354_);
lean_dec(v___x_1426_);
lean_inc(v___x_1435_);
v___x_1436_ = l_Lean_Syntax_matchesNull(v___x_1435_, v___x_1354_);
if (v___x_1436_ == 0)
{
lean_object* v___x_1437_; lean_object* v___x_1438_; 
lean_dec(v___x_1435_);
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1437_ = lean_box(0);
v___x_1438_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1438_, 0, v___x_1437_);
lean_ctor_set(v___x_1438_, 1, v_a_1343_);
return v___x_1438_;
}
else
{
lean_object* v___x_1439_; lean_object* v___x_1440_; lean_object* v___x_1441_; uint8_t v___x_1442_; 
v___x_1439_ = lean_unsigned_to_nat(10u);
v___x_1440_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1439_);
v___x_1441_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1));
v___x_1442_ = l_Lean_Syntax_isOfKind(v___x_1440_, v___x_1441_);
if (v___x_1442_ == 0)
{
lean_object* v___x_1443_; lean_object* v___x_1444_; 
lean_dec(v___x_1435_);
lean_dec(v___x_1355_);
lean_dec(v___x_1349_);
v___x_1443_ = lean_box(0);
v___x_1444_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1444_, 0, v___x_1443_);
lean_ctor_set(v___x_1444_, 1, v_a_1343_);
return v___x_1444_;
}
else
{
lean_object* v___x_1445_; lean_object* v___x_1446_; lean_object* v___x_1447_; lean_object* v_ref_1448_; uint8_t v___x_1449_; lean_object* v___x_1450_; lean_object* v___x_1451_; lean_object* v___x_1452_; lean_object* v___x_1453_; lean_object* v___x_1454_; lean_object* v___x_1455_; 
v___x_1445_ = l_Lean_Syntax_getArg(v___x_1435_, v___x_1348_);
lean_dec(v___x_1435_);
v___x_1446_ = lean_unsigned_to_nat(11u);
v___x_1447_ = l_Lean_Syntax_getArg(v___x_1355_, v___x_1446_);
lean_dec(v___x_1355_);
v_ref_1448_ = l_Lean_replaceRef(v___x_1349_, v_a_1342_);
lean_dec(v___x_1349_);
v___x_1449_ = 0;
v___x_1450_ = l_Lean_SourceInfo_fromRef(v_ref_1448_, v___x_1449_);
lean_dec(v_ref_1448_);
v___x_1451_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__1));
v___x_1452_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termDD_____00__closed__2));
lean_inc(v___x_1450_);
v___x_1453_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1453_, 0, v___x_1450_);
lean_ctor_set(v___x_1453_, 1, v___x_1452_);
v___x_1454_ = l_Lean_Syntax_node3(v___x_1450_, v___x_1451_, v___x_1453_, v___x_1447_, v___x_1445_);
v___x_1455_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1455_, 0, v___x_1454_);
lean_ctor_set(v___x_1455_, 1, v_a_1343_);
return v___x_1455_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__d2B__1___boxed(lean_object* v_x_1456_, lean_object* v_a_1457_, lean_object* v_a_1458_){
_start:
{
lean_object* v_res_1459_; 
v_res_1459_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__d2B__1(v_x_1456_, v_a_1457_, v_a_1458_);
lean_dec(v_a_1457_);
return v_res_1459_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__1(void){
_start:
{
lean_object* v___x_1473_; lean_object* v___x_1474_; 
v___x_1473_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__0));
v___x_1474_ = l_String_toRawSubstring_x27(v___x_1473_);
return v___x_1474_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1(lean_object* v_x_1489_, lean_object* v_a_1490_, lean_object* v_a_1491_){
_start:
{
lean_object* v___x_1492_; lean_object* v___x_1493_; uint8_t v___x_1494_; 
v___x_1492_ = lean_box(0);
v___x_1493_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__1));
v___x_1494_ = l_Lean_Syntax_isOfKind(v_x_1489_, v___x_1493_);
if (v___x_1494_ == 0)
{
lean_object* v___x_1495_; lean_object* v___x_1496_; 
v___x_1495_ = lean_box(1);
v___x_1496_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1496_, 0, v___x_1495_);
lean_ctor_set(v___x_1496_, 1, v_a_1491_);
return v___x_1496_;
}
else
{
lean_object* v_quotContext_1497_; lean_object* v_currMacroScope_1498_; lean_object* v_ref_1499_; uint8_t v___x_1500_; lean_object* v___x_1501_; lean_object* v___x_1502_; lean_object* v___x_1503_; lean_object* v___x_1504_; lean_object* v___x_1505_; lean_object* v___x_1506_; lean_object* v___x_1507_; lean_object* v___x_1508_; lean_object* v___x_1509_; lean_object* v___x_1510_; lean_object* v___x_1511_; lean_object* v___x_1512_; lean_object* v___x_1513_; lean_object* v___x_1514_; lean_object* v___x_1515_; lean_object* v___x_1516_; lean_object* v___x_1517_; lean_object* v___x_1518_; lean_object* v___x_1519_; lean_object* v___x_1520_; lean_object* v___x_1521_; lean_object* v___x_1522_; lean_object* v___x_1523_; lean_object* v___x_1524_; lean_object* v___x_1525_; lean_object* v___x_1526_; lean_object* v___x_1527_; lean_object* v___x_1528_; lean_object* v___x_1529_; lean_object* v___x_1530_; lean_object* v___x_1531_; lean_object* v___x_1532_; lean_object* v___x_1533_; lean_object* v___x_1534_; lean_object* v___x_1535_; lean_object* v___x_1536_; lean_object* v___x_1537_; lean_object* v___x_1538_; lean_object* v___x_1539_; lean_object* v___x_1540_; lean_object* v___x_1541_; lean_object* v___x_1542_; lean_object* v___x_1543_; lean_object* v___x_1544_; lean_object* v___x_1545_; lean_object* v___x_1546_; lean_object* v___x_1547_; lean_object* v___x_1548_; lean_object* v___x_1549_; lean_object* v___x_1550_; lean_object* v___x_1551_; lean_object* v___x_1552_; lean_object* v___x_1553_; lean_object* v___x_1554_; lean_object* v___x_1555_; lean_object* v___x_1556_; 
v_quotContext_1497_ = lean_ctor_get(v_a_1490_, 1);
v_currMacroScope_1498_ = lean_ctor_get(v_a_1490_, 2);
v_ref_1499_ = lean_ctor_get(v_a_1490_, 5);
v___x_1500_ = 0;
v___x_1501_ = l_Lean_SourceInfo_fromRef(v_ref_1499_, v___x_1500_);
v___x_1502_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
v___x_1503_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__1);
v___x_1504_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__2));
lean_inc_n(v_currMacroScope_1498_, 7);
lean_inc_n(v_quotContext_1497_, 7);
v___x_1505_ = l_Lean_addMacroScope(v_quotContext_1497_, v___x_1504_, v_currMacroScope_1498_);
v___x_1506_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___closed__5));
lean_inc_n(v___x_1501_, 17);
v___x_1507_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1507_, 0, v___x_1501_);
lean_ctor_set(v___x_1507_, 1, v___x_1503_);
lean_ctor_set(v___x_1507_, 2, v___x_1505_);
lean_ctor_set(v___x_1507_, 3, v___x_1506_);
v___x_1508_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__12));
v___x_1509_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14);
v___x_1510_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_1511_ = l_Lean_addMacroScope(v_quotContext_1497_, v___x_1510_, v_currMacroScope_1498_);
v___x_1512_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30);
v___x_1513_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1513_, 0, v___x_1501_);
lean_ctor_set(v___x_1513_, 1, v___x_1509_);
lean_ctor_set(v___x_1513_, 2, v___x_1511_);
lean_ctor_set(v___x_1513_, 3, v___x_1512_);
v___x_1514_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32);
v___x_1515_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_1516_ = l_Lean_addMacroScope(v_quotContext_1497_, v___x_1515_, v_currMacroScope_1498_);
v___x_1517_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45);
v___x_1518_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1518_, 0, v___x_1501_);
lean_ctor_set(v___x_1518_, 1, v___x_1514_);
lean_ctor_set(v___x_1518_, 2, v___x_1516_);
lean_ctor_set(v___x_1518_, 3, v___x_1517_);
v___x_1519_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47);
v___x_1520_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_1521_ = l_Lean_addMacroScope(v_quotContext_1497_, v___x_1520_, v_currMacroScope_1498_);
v___x_1522_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60);
v___x_1523_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1523_, 0, v___x_1501_);
lean_ctor_set(v___x_1523_, 1, v___x_1519_);
lean_ctor_set(v___x_1523_, 2, v___x_1521_);
lean_ctor_set(v___x_1523_, 3, v___x_1522_);
v___x_1524_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__62));
v___x_1525_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__64));
v___x_1526_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__65));
v___x_1527_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1527_, 0, v___x_1501_);
lean_ctor_set(v___x_1527_, 1, v___x_1526_);
v___x_1528_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__67));
v___x_1529_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__69);
v___x_1530_ = l_Lean_addMacroScope(v_quotContext_1497_, v___x_1492_, v_currMacroScope_1498_);
v___x_1531_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__80));
v___x_1532_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1532_, 0, v___x_1501_);
lean_ctor_set(v___x_1532_, 1, v___x_1529_);
lean_ctor_set(v___x_1532_, 2, v___x_1530_);
lean_ctor_set(v___x_1532_, 3, v___x_1531_);
v___x_1533_ = l_Lean_Syntax_node1(v___x_1501_, v___x_1528_, v___x_1532_);
v___x_1534_ = l_Lean_Syntax_node2(v___x_1501_, v___x_1525_, v___x_1527_, v___x_1533_);
v___x_1535_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__82);
v___x_1536_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83));
v___x_1537_ = l_Lean_addMacroScope(v_quotContext_1497_, v___x_1536_, v_currMacroScope_1498_);
v___x_1538_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__87));
v___x_1539_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1539_, 0, v___x_1501_);
lean_ctor_set(v___x_1539_, 1, v___x_1535_);
lean_ctor_set(v___x_1539_, 2, v___x_1537_);
lean_ctor_set(v___x_1539_, 3, v___x_1538_);
v___x_1540_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89);
v___x_1541_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_1542_ = l_Lean_addMacroScope(v_quotContext_1497_, v___x_1541_, v_currMacroScope_1498_);
v___x_1543_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102);
v___x_1544_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1544_, 0, v___x_1501_);
lean_ctor_set(v___x_1544_, 1, v___x_1540_);
lean_ctor_set(v___x_1544_, 2, v___x_1542_);
lean_ctor_set(v___x_1544_, 3, v___x_1543_);
v___x_1545_ = l_Lean_Syntax_node1(v___x_1501_, v___x_1508_, v___x_1544_);
v___x_1546_ = l_Lean_Syntax_node2(v___x_1501_, v___x_1502_, v___x_1539_, v___x_1545_);
v___x_1547_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__103));
v___x_1548_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1548_, 0, v___x_1501_);
lean_ctor_set(v___x_1548_, 1, v___x_1547_);
v___x_1549_ = l_Lean_Syntax_node3(v___x_1501_, v___x_1524_, v___x_1534_, v___x_1546_, v___x_1548_);
v___x_1550_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1));
v___x_1551_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__2));
v___x_1552_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1552_, 0, v___x_1501_);
lean_ctor_set(v___x_1552_, 1, v___x_1551_);
v___x_1553_ = l_Lean_Syntax_node1(v___x_1501_, v___x_1550_, v___x_1552_);
v___x_1554_ = l_Lean_Syntax_node5(v___x_1501_, v___x_1508_, v___x_1513_, v___x_1518_, v___x_1523_, v___x_1549_, v___x_1553_);
v___x_1555_ = l_Lean_Syntax_node2(v___x_1501_, v___x_1502_, v___x_1507_, v___x_1554_);
v___x_1556_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1556_, 0, v___x_1555_);
lean_ctor_set(v___x_1556_, 1, v_a_1491_);
return v___x_1556_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1___boxed(lean_object* v_x_1557_, lean_object* v_a_1558_, lean_object* v_a_1559_){
_start:
{
lean_object* v_res_1560_; 
v_res_1560_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termCC__1(v_x_1557_, v_a_1558_, v_a_1559_);
lean_dec_ref(v_a_1558_);
return v_res_1560_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__coreB__1(lean_object* v_x_1561_, lean_object* v_a_1562_, lean_object* v_a_1563_){
_start:
{
lean_object* v___x_1564_; uint8_t v___x_1565_; 
v___x_1564_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
lean_inc(v_x_1561_);
v___x_1565_ = l_Lean_Syntax_isOfKind(v_x_1561_, v___x_1564_);
if (v___x_1565_ == 0)
{
lean_object* v___x_1566_; lean_object* v___x_1567_; 
lean_dec(v_x_1561_);
v___x_1566_ = lean_box(0);
v___x_1567_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1567_, 0, v___x_1566_);
lean_ctor_set(v___x_1567_, 1, v_a_1563_);
return v___x_1567_;
}
else
{
lean_object* v___x_1568_; lean_object* v___x_1569_; lean_object* v___x_1570_; uint8_t v___x_1571_; 
v___x_1568_ = lean_unsigned_to_nat(0u);
v___x_1569_ = l_Lean_Syntax_getArg(v_x_1561_, v___x_1568_);
v___x_1570_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__1));
lean_inc(v___x_1569_);
v___x_1571_ = l_Lean_Syntax_isOfKind(v___x_1569_, v___x_1570_);
if (v___x_1571_ == 0)
{
lean_object* v___x_1572_; lean_object* v___x_1573_; 
lean_dec(v___x_1569_);
lean_dec(v_x_1561_);
v___x_1572_ = lean_box(0);
v___x_1573_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1573_, 0, v___x_1572_);
lean_ctor_set(v___x_1573_, 1, v_a_1563_);
return v___x_1573_;
}
else
{
lean_object* v___x_1574_; lean_object* v___x_1575_; lean_object* v___x_1576_; uint8_t v___x_1577_; 
v___x_1574_ = lean_unsigned_to_nat(1u);
v___x_1575_ = l_Lean_Syntax_getArg(v_x_1561_, v___x_1574_);
lean_dec(v_x_1561_);
v___x_1576_ = lean_unsigned_to_nat(5u);
lean_inc(v___x_1575_);
v___x_1577_ = l_Lean_Syntax_matchesNull(v___x_1575_, v___x_1576_);
if (v___x_1577_ == 0)
{
lean_object* v___x_1578_; lean_object* v___x_1579_; 
lean_dec(v___x_1575_);
lean_dec(v___x_1569_);
v___x_1578_ = lean_box(0);
v___x_1579_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1579_, 0, v___x_1578_);
lean_ctor_set(v___x_1579_, 1, v_a_1563_);
return v___x_1579_;
}
else
{
lean_object* v___x_1580_; lean_object* v___x_1581_; uint8_t v___x_1582_; 
v___x_1580_ = l_Lean_Syntax_getArg(v___x_1575_, v___x_1568_);
v___x_1581_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_1582_ = l_Lean_Syntax_matchesIdent(v___x_1580_, v___x_1581_);
lean_dec(v___x_1580_);
if (v___x_1582_ == 0)
{
lean_object* v___x_1583_; lean_object* v___x_1584_; 
lean_dec(v___x_1575_);
lean_dec(v___x_1569_);
v___x_1583_ = lean_box(0);
v___x_1584_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1584_, 0, v___x_1583_);
lean_ctor_set(v___x_1584_, 1, v_a_1563_);
return v___x_1584_;
}
else
{
lean_object* v___x_1585_; lean_object* v___x_1586_; uint8_t v___x_1587_; 
v___x_1585_ = l_Lean_Syntax_getArg(v___x_1575_, v___x_1574_);
v___x_1586_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_1587_ = l_Lean_Syntax_matchesIdent(v___x_1585_, v___x_1586_);
lean_dec(v___x_1585_);
if (v___x_1587_ == 0)
{
lean_object* v___x_1588_; lean_object* v___x_1589_; 
lean_dec(v___x_1575_);
lean_dec(v___x_1569_);
v___x_1588_ = lean_box(0);
v___x_1589_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1589_, 0, v___x_1588_);
lean_ctor_set(v___x_1589_, 1, v_a_1563_);
return v___x_1589_;
}
else
{
lean_object* v___x_1590_; lean_object* v___x_1591_; lean_object* v___x_1592_; uint8_t v___x_1593_; 
v___x_1590_ = lean_unsigned_to_nat(2u);
v___x_1591_ = l_Lean_Syntax_getArg(v___x_1575_, v___x_1590_);
v___x_1592_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_1593_ = l_Lean_Syntax_matchesIdent(v___x_1591_, v___x_1592_);
lean_dec(v___x_1591_);
if (v___x_1593_ == 0)
{
lean_object* v___x_1594_; lean_object* v___x_1595_; 
lean_dec(v___x_1575_);
lean_dec(v___x_1569_);
v___x_1594_ = lean_box(0);
v___x_1595_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1595_, 0, v___x_1594_);
lean_ctor_set(v___x_1595_, 1, v_a_1563_);
return v___x_1595_;
}
else
{
lean_object* v___x_1596_; lean_object* v___x_1597_; uint8_t v___x_1598_; 
v___x_1596_ = lean_unsigned_to_nat(3u);
v___x_1597_ = l_Lean_Syntax_getArg(v___x_1575_, v___x_1596_);
lean_inc(v___x_1597_);
v___x_1598_ = l_Lean_Syntax_isOfKind(v___x_1597_, v___x_1564_);
if (v___x_1598_ == 0)
{
lean_object* v___x_1599_; lean_object* v___x_1600_; 
lean_dec(v___x_1597_);
lean_dec(v___x_1575_);
lean_dec(v___x_1569_);
v___x_1599_ = lean_box(0);
v___x_1600_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1600_, 0, v___x_1599_);
lean_ctor_set(v___x_1600_, 1, v_a_1563_);
return v___x_1600_;
}
else
{
lean_object* v___x_1601_; lean_object* v___x_1602_; uint8_t v___x_1603_; 
v___x_1601_ = l_Lean_Syntax_getArg(v___x_1597_, v___x_1568_);
v___x_1602_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__83));
v___x_1603_ = l_Lean_Syntax_matchesIdent(v___x_1601_, v___x_1602_);
lean_dec(v___x_1601_);
if (v___x_1603_ == 0)
{
lean_object* v___x_1604_; lean_object* v___x_1605_; 
lean_dec(v___x_1597_);
lean_dec(v___x_1575_);
lean_dec(v___x_1569_);
v___x_1604_ = lean_box(0);
v___x_1605_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1605_, 0, v___x_1604_);
lean_ctor_set(v___x_1605_, 1, v_a_1563_);
return v___x_1605_;
}
else
{
lean_object* v___x_1606_; uint8_t v___x_1607_; 
v___x_1606_ = l_Lean_Syntax_getArg(v___x_1597_, v___x_1574_);
lean_dec(v___x_1597_);
lean_inc(v___x_1606_);
v___x_1607_ = l_Lean_Syntax_matchesNull(v___x_1606_, v___x_1574_);
if (v___x_1607_ == 0)
{
lean_object* v___x_1608_; lean_object* v___x_1609_; 
lean_dec(v___x_1606_);
lean_dec(v___x_1575_);
lean_dec(v___x_1569_);
v___x_1608_ = lean_box(0);
v___x_1609_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1609_, 0, v___x_1608_);
lean_ctor_set(v___x_1609_, 1, v_a_1563_);
return v___x_1609_;
}
else
{
lean_object* v___x_1610_; lean_object* v___x_1611_; uint8_t v___x_1612_; 
v___x_1610_ = l_Lean_Syntax_getArg(v___x_1606_, v___x_1568_);
lean_dec(v___x_1606_);
v___x_1611_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_1612_ = l_Lean_Syntax_matchesIdent(v___x_1610_, v___x_1611_);
lean_dec(v___x_1610_);
if (v___x_1612_ == 0)
{
lean_object* v___x_1613_; lean_object* v___x_1614_; 
lean_dec(v___x_1575_);
lean_dec(v___x_1569_);
v___x_1613_ = lean_box(0);
v___x_1614_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1614_, 0, v___x_1613_);
lean_ctor_set(v___x_1614_, 1, v_a_1563_);
return v___x_1614_;
}
else
{
lean_object* v___x_1615_; lean_object* v___x_1616_; lean_object* v___x_1617_; uint8_t v___x_1618_; 
v___x_1615_ = lean_unsigned_to_nat(4u);
v___x_1616_ = l_Lean_Syntax_getArg(v___x_1575_, v___x_1615_);
lean_dec(v___x_1575_);
v___x_1617_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termMO___closed__1));
v___x_1618_ = l_Lean_Syntax_isOfKind(v___x_1616_, v___x_1617_);
if (v___x_1618_ == 0)
{
lean_object* v___x_1619_; lean_object* v___x_1620_; 
lean_dec(v___x_1569_);
v___x_1619_ = lean_box(0);
v___x_1620_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1620_, 0, v___x_1619_);
lean_ctor_set(v___x_1620_, 1, v_a_1563_);
return v___x_1620_;
}
else
{
lean_object* v_ref_1621_; uint8_t v___x_1622_; lean_object* v___x_1623_; lean_object* v___x_1624_; lean_object* v___x_1625_; lean_object* v___x_1626_; lean_object* v___x_1627_; lean_object* v___x_1628_; 
v_ref_1621_ = l_Lean_replaceRef(v___x_1569_, v_a_1562_);
lean_dec(v___x_1569_);
v___x_1622_ = 0;
v___x_1623_ = l_Lean_SourceInfo_fromRef(v_ref_1621_, v___x_1622_);
lean_dec(v_ref_1621_);
v___x_1624_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__1));
v___x_1625_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termCC___closed__2));
lean_inc(v___x_1623_);
v___x_1626_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1626_, 0, v___x_1623_);
lean_ctor_set(v___x_1626_, 1, v___x_1625_);
v___x_1627_ = l_Lean_Syntax_node1(v___x_1623_, v___x_1624_, v___x_1626_);
v___x_1628_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1628_, 0, v___x_1627_);
lean_ctor_set(v___x_1628_, 1, v_a_1563_);
return v___x_1628_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__coreB__1___boxed(lean_object* v_x_1629_, lean_object* v_a_1630_, lean_object* v_a_1631_){
_start:
{
lean_object* v_res_1632_; 
v_res_1632_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__coreB__1(v_x_1629_, v_a_1630_, v_a_1631_);
lean_dec(v_a_1630_);
return v_res_1632_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__1(void){
_start:
{
lean_object* v___x_1646_; lean_object* v___x_1647_; 
v___x_1646_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__0));
v___x_1647_ = l_String_toRawSubstring_x27(v___x_1646_);
return v___x_1647_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1(lean_object* v_x_1667_, lean_object* v_a_1668_, lean_object* v_a_1669_){
_start:
{
lean_object* v___x_1670_; uint8_t v___x_1671_; 
v___x_1670_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__1));
v___x_1671_ = l_Lean_Syntax_isOfKind(v_x_1667_, v___x_1670_);
if (v___x_1671_ == 0)
{
lean_object* v___x_1672_; lean_object* v___x_1673_; 
v___x_1672_ = lean_box(1);
v___x_1673_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1673_, 0, v___x_1672_);
lean_ctor_set(v___x_1673_, 1, v_a_1669_);
return v___x_1673_;
}
else
{
lean_object* v_quotContext_1674_; lean_object* v_currMacroScope_1675_; lean_object* v_ref_1676_; uint8_t v___x_1677_; lean_object* v___x_1678_; lean_object* v___x_1679_; lean_object* v___x_1680_; lean_object* v___x_1681_; lean_object* v___x_1682_; lean_object* v___x_1683_; lean_object* v___x_1684_; lean_object* v___x_1685_; lean_object* v___x_1686_; lean_object* v___x_1687_; lean_object* v___x_1688_; lean_object* v___x_1689_; lean_object* v___x_1690_; lean_object* v___x_1691_; lean_object* v___x_1692_; lean_object* v___x_1693_; lean_object* v___x_1694_; lean_object* v___x_1695_; lean_object* v___x_1696_; lean_object* v___x_1697_; lean_object* v___x_1698_; lean_object* v___x_1699_; lean_object* v___x_1700_; lean_object* v___x_1701_; lean_object* v___x_1702_; lean_object* v___x_1703_; lean_object* v___x_1704_; lean_object* v___x_1705_; lean_object* v___x_1706_; lean_object* v___x_1707_; lean_object* v___x_1708_; lean_object* v___x_1709_; lean_object* v___x_1710_; lean_object* v___x_1711_; lean_object* v___x_1712_; lean_object* v___x_1713_; lean_object* v___x_1714_; lean_object* v___x_1715_; lean_object* v___x_1716_; lean_object* v___x_1717_; lean_object* v___x_1718_; lean_object* v___x_1719_; lean_object* v___x_1720_; lean_object* v___x_1721_; lean_object* v___x_1722_; lean_object* v___x_1723_; lean_object* v___x_1724_; lean_object* v___x_1725_; lean_object* v___x_1726_; lean_object* v___x_1727_; lean_object* v___x_1728_; lean_object* v___x_1729_; lean_object* v___x_1730_; lean_object* v___x_1731_; lean_object* v___x_1732_; lean_object* v___x_1733_; lean_object* v___x_1734_; lean_object* v___x_1735_; lean_object* v___x_1736_; lean_object* v___x_1737_; lean_object* v___x_1738_; lean_object* v___x_1739_; lean_object* v___x_1740_; lean_object* v___x_1741_; lean_object* v___x_1742_; lean_object* v___x_1743_; lean_object* v___x_1744_; lean_object* v___x_1745_; lean_object* v___x_1746_; lean_object* v___x_1747_; lean_object* v___x_1748_; lean_object* v___x_1749_; lean_object* v___x_1750_; 
v_quotContext_1674_ = lean_ctor_get(v_a_1668_, 1);
v_currMacroScope_1675_ = lean_ctor_get(v_a_1668_, 2);
v_ref_1676_ = lean_ctor_get(v_a_1668_, 5);
v___x_1677_ = 0;
v___x_1678_ = l_Lean_SourceInfo_fromRef(v_ref_1676_, v___x_1677_);
v___x_1679_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
v___x_1680_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__1);
v___x_1681_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__2));
lean_inc_n(v_currMacroScope_1675_, 11);
lean_inc_n(v_quotContext_1674_, 11);
v___x_1682_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1681_, v_currMacroScope_1675_);
v___x_1683_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___closed__7));
lean_inc_n(v___x_1678_, 12);
v___x_1684_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1684_, 0, v___x_1678_);
lean_ctor_set(v___x_1684_, 1, v___x_1680_);
lean_ctor_set(v___x_1684_, 2, v___x_1682_);
lean_ctor_set(v___x_1684_, 3, v___x_1683_);
v___x_1685_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__12));
v___x_1686_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__14);
v___x_1687_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_1688_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1687_, v_currMacroScope_1675_);
v___x_1689_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__30);
v___x_1690_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1690_, 0, v___x_1678_);
lean_ctor_set(v___x_1690_, 1, v___x_1686_);
lean_ctor_set(v___x_1690_, 2, v___x_1688_);
lean_ctor_set(v___x_1690_, 3, v___x_1689_);
v___x_1691_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__32);
v___x_1692_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_1693_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1692_, v_currMacroScope_1675_);
v___x_1694_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__45);
v___x_1695_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1695_, 0, v___x_1678_);
lean_ctor_set(v___x_1695_, 1, v___x_1691_);
lean_ctor_set(v___x_1695_, 2, v___x_1693_);
lean_ctor_set(v___x_1695_, 3, v___x_1694_);
v___x_1696_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__47);
v___x_1697_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_1698_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1697_, v_currMacroScope_1675_);
v___x_1699_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__60);
v___x_1700_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1700_, 0, v___x_1678_);
lean_ctor_set(v___x_1700_, 1, v___x_1696_);
lean_ctor_set(v___x_1700_, 2, v___x_1698_);
lean_ctor_set(v___x_1700_, 3, v___x_1699_);
v___x_1701_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__105);
v___x_1702_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106));
v___x_1703_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1702_, v_currMacroScope_1675_);
v___x_1704_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__118);
v___x_1705_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1705_, 0, v___x_1678_);
lean_ctor_set(v___x_1705_, 1, v___x_1701_);
lean_ctor_set(v___x_1705_, 2, v___x_1703_);
lean_ctor_set(v___x_1705_, 3, v___x_1704_);
v___x_1706_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__120);
v___x_1707_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121));
v___x_1708_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1707_, v_currMacroScope_1675_);
v___x_1709_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__133);
v___x_1710_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1710_, 0, v___x_1678_);
lean_ctor_set(v___x_1710_, 1, v___x_1706_);
lean_ctor_set(v___x_1710_, 2, v___x_1708_);
lean_ctor_set(v___x_1710_, 3, v___x_1709_);
v___x_1711_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__135);
v___x_1712_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136));
v___x_1713_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1712_, v_currMacroScope_1675_);
v___x_1714_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__148);
v___x_1715_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1715_, 0, v___x_1678_);
lean_ctor_set(v___x_1715_, 1, v___x_1711_);
lean_ctor_set(v___x_1715_, 2, v___x_1713_);
lean_ctor_set(v___x_1715_, 3, v___x_1714_);
v___x_1716_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__150);
v___x_1717_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151));
v___x_1718_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1717_, v_currMacroScope_1675_);
v___x_1719_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__163);
v___x_1720_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1720_, 0, v___x_1678_);
lean_ctor_set(v___x_1720_, 1, v___x_1716_);
lean_ctor_set(v___x_1720_, 2, v___x_1718_);
lean_ctor_set(v___x_1720_, 3, v___x_1719_);
v___x_1721_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__165);
v___x_1722_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166));
v___x_1723_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1722_, v_currMacroScope_1675_);
v___x_1724_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__178);
v___x_1725_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1725_, 0, v___x_1678_);
lean_ctor_set(v___x_1725_, 1, v___x_1721_);
lean_ctor_set(v___x_1725_, 2, v___x_1723_);
lean_ctor_set(v___x_1725_, 3, v___x_1724_);
v___x_1726_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__180);
v___x_1727_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__181));
v___x_1728_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1727_, v_currMacroScope_1675_);
v___x_1729_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__193);
v___x_1730_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1730_, 0, v___x_1678_);
lean_ctor_set(v___x_1730_, 1, v___x_1726_);
lean_ctor_set(v___x_1730_, 2, v___x_1728_);
lean_ctor_set(v___x_1730_, 3, v___x_1729_);
v___x_1731_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__89);
v___x_1732_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_1733_ = l_Lean_addMacroScope(v_quotContext_1674_, v___x_1732_, v_currMacroScope_1675_);
v___x_1734_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102, &lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__102);
v___x_1735_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1735_, 0, v___x_1678_);
lean_ctor_set(v___x_1735_, 1, v___x_1731_);
lean_ctor_set(v___x_1735_, 2, v___x_1733_);
lean_ctor_set(v___x_1735_, 3, v___x_1734_);
v___x_1736_ = lean_unsigned_to_nat(10u);
v___x_1737_ = lean_mk_empty_array_with_capacity(v___x_1736_);
v___x_1738_ = lean_array_push(v___x_1737_, v___x_1690_);
v___x_1739_ = lean_array_push(v___x_1738_, v___x_1695_);
v___x_1740_ = lean_array_push(v___x_1739_, v___x_1700_);
v___x_1741_ = lean_array_push(v___x_1740_, v___x_1705_);
v___x_1742_ = lean_array_push(v___x_1741_, v___x_1710_);
v___x_1743_ = lean_array_push(v___x_1742_, v___x_1715_);
v___x_1744_ = lean_array_push(v___x_1743_, v___x_1720_);
v___x_1745_ = lean_array_push(v___x_1744_, v___x_1725_);
v___x_1746_ = lean_array_push(v___x_1745_, v___x_1730_);
v___x_1747_ = lean_array_push(v___x_1746_, v___x_1735_);
v___x_1748_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_1748_, 0, v___x_1678_);
lean_ctor_set(v___x_1748_, 1, v___x_1685_);
lean_ctor_set(v___x_1748_, 2, v___x_1747_);
v___x_1749_ = l_Lean_Syntax_node2(v___x_1678_, v___x_1679_, v___x_1684_, v___x_1748_);
v___x_1750_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1750_, 0, v___x_1749_);
lean_ctor_set(v___x_1750_, 1, v_a_1669_);
return v___x_1750_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1___boxed(lean_object* v_x_1751_, lean_object* v_a_1752_, lean_object* v_a_1753_){
_start:
{
lean_object* v_res_1754_; 
v_res_1754_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termST__1(v_x_1751_, v_a_1752_, v_a_1753_);
lean_dec_ref(v_a_1752_);
return v_res_1754_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muState__1(lean_object* v_x_1755_, lean_object* v_a_1756_, lean_object* v_a_1757_){
_start:
{
lean_object* v___x_1758_; uint8_t v___x_1759_; 
v___x_1758_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__4));
lean_inc(v_x_1755_);
v___x_1759_ = l_Lean_Syntax_isOfKind(v_x_1755_, v___x_1758_);
if (v___x_1759_ == 0)
{
lean_object* v___x_1760_; lean_object* v___x_1761_; 
lean_dec(v_x_1755_);
v___x_1760_ = lean_box(0);
v___x_1761_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1761_, 0, v___x_1760_);
lean_ctor_set(v___x_1761_, 1, v_a_1757_);
return v___x_1761_;
}
else
{
lean_object* v___x_1762_; lean_object* v___x_1763_; lean_object* v___x_1764_; uint8_t v___x_1765_; 
v___x_1762_ = lean_unsigned_to_nat(0u);
v___x_1763_ = l_Lean_Syntax_getArg(v_x_1755_, v___x_1762_);
v___x_1764_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muRw__1___closed__1));
lean_inc(v___x_1763_);
v___x_1765_ = l_Lean_Syntax_isOfKind(v___x_1763_, v___x_1764_);
if (v___x_1765_ == 0)
{
lean_object* v___x_1766_; lean_object* v___x_1767_; 
lean_dec(v___x_1763_);
lean_dec(v_x_1755_);
v___x_1766_ = lean_box(0);
v___x_1767_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1767_, 0, v___x_1766_);
lean_ctor_set(v___x_1767_, 1, v_a_1757_);
return v___x_1767_;
}
else
{
lean_object* v___x_1768_; lean_object* v___x_1769_; lean_object* v___x_1770_; uint8_t v___x_1771_; 
v___x_1768_ = lean_unsigned_to_nat(1u);
v___x_1769_ = l_Lean_Syntax_getArg(v_x_1755_, v___x_1768_);
lean_dec(v_x_1755_);
v___x_1770_ = lean_unsigned_to_nat(10u);
lean_inc(v___x_1769_);
v___x_1771_ = l_Lean_Syntax_matchesNull(v___x_1769_, v___x_1770_);
if (v___x_1771_ == 0)
{
lean_object* v___x_1772_; lean_object* v___x_1773_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1772_ = lean_box(0);
v___x_1773_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1773_, 0, v___x_1772_);
lean_ctor_set(v___x_1773_, 1, v_a_1757_);
return v___x_1773_;
}
else
{
lean_object* v___x_1774_; lean_object* v___x_1775_; uint8_t v___x_1776_; 
v___x_1774_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1762_);
v___x_1775_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__15));
v___x_1776_ = l_Lean_Syntax_matchesIdent(v___x_1774_, v___x_1775_);
lean_dec(v___x_1774_);
if (v___x_1776_ == 0)
{
lean_object* v___x_1777_; lean_object* v___x_1778_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1777_ = lean_box(0);
v___x_1778_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1778_, 0, v___x_1777_);
lean_ctor_set(v___x_1778_, 1, v_a_1757_);
return v___x_1778_;
}
else
{
lean_object* v___x_1779_; lean_object* v___x_1780_; uint8_t v___x_1781_; 
v___x_1779_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1768_);
v___x_1780_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__33));
v___x_1781_ = l_Lean_Syntax_matchesIdent(v___x_1779_, v___x_1780_);
lean_dec(v___x_1779_);
if (v___x_1781_ == 0)
{
lean_object* v___x_1782_; lean_object* v___x_1783_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1782_ = lean_box(0);
v___x_1783_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1783_, 0, v___x_1782_);
lean_ctor_set(v___x_1783_, 1, v_a_1757_);
return v___x_1783_;
}
else
{
lean_object* v___x_1784_; lean_object* v___x_1785_; lean_object* v___x_1786_; uint8_t v___x_1787_; 
v___x_1784_ = lean_unsigned_to_nat(2u);
v___x_1785_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1784_);
v___x_1786_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__48));
v___x_1787_ = l_Lean_Syntax_matchesIdent(v___x_1785_, v___x_1786_);
lean_dec(v___x_1785_);
if (v___x_1787_ == 0)
{
lean_object* v___x_1788_; lean_object* v___x_1789_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1788_ = lean_box(0);
v___x_1789_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1789_, 0, v___x_1788_);
lean_ctor_set(v___x_1789_, 1, v_a_1757_);
return v___x_1789_;
}
else
{
lean_object* v___x_1790_; lean_object* v___x_1791_; lean_object* v___x_1792_; uint8_t v___x_1793_; 
v___x_1790_ = lean_unsigned_to_nat(3u);
v___x_1791_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1790_);
v___x_1792_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__106));
v___x_1793_ = l_Lean_Syntax_matchesIdent(v___x_1791_, v___x_1792_);
lean_dec(v___x_1791_);
if (v___x_1793_ == 0)
{
lean_object* v___x_1794_; lean_object* v___x_1795_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1794_ = lean_box(0);
v___x_1795_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1795_, 0, v___x_1794_);
lean_ctor_set(v___x_1795_, 1, v_a_1757_);
return v___x_1795_;
}
else
{
lean_object* v___x_1796_; lean_object* v___x_1797_; lean_object* v___x_1798_; uint8_t v___x_1799_; 
v___x_1796_ = lean_unsigned_to_nat(4u);
v___x_1797_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1796_);
v___x_1798_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__121));
v___x_1799_ = l_Lean_Syntax_matchesIdent(v___x_1797_, v___x_1798_);
lean_dec(v___x_1797_);
if (v___x_1799_ == 0)
{
lean_object* v___x_1800_; lean_object* v___x_1801_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1800_ = lean_box(0);
v___x_1801_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1801_, 0, v___x_1800_);
lean_ctor_set(v___x_1801_, 1, v_a_1757_);
return v___x_1801_;
}
else
{
lean_object* v___x_1802_; lean_object* v___x_1803_; lean_object* v___x_1804_; uint8_t v___x_1805_; 
v___x_1802_ = lean_unsigned_to_nat(5u);
v___x_1803_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1802_);
v___x_1804_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__136));
v___x_1805_ = l_Lean_Syntax_matchesIdent(v___x_1803_, v___x_1804_);
lean_dec(v___x_1803_);
if (v___x_1805_ == 0)
{
lean_object* v___x_1806_; lean_object* v___x_1807_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1806_ = lean_box(0);
v___x_1807_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1807_, 0, v___x_1806_);
lean_ctor_set(v___x_1807_, 1, v_a_1757_);
return v___x_1807_;
}
else
{
lean_object* v___x_1808_; lean_object* v___x_1809_; lean_object* v___x_1810_; uint8_t v___x_1811_; 
v___x_1808_ = lean_unsigned_to_nat(6u);
v___x_1809_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1808_);
v___x_1810_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__151));
v___x_1811_ = l_Lean_Syntax_matchesIdent(v___x_1809_, v___x_1810_);
lean_dec(v___x_1809_);
if (v___x_1811_ == 0)
{
lean_object* v___x_1812_; lean_object* v___x_1813_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1812_ = lean_box(0);
v___x_1813_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1813_, 0, v___x_1812_);
lean_ctor_set(v___x_1813_, 1, v_a_1757_);
return v___x_1813_;
}
else
{
lean_object* v___x_1814_; lean_object* v___x_1815_; lean_object* v___x_1816_; uint8_t v___x_1817_; 
v___x_1814_ = lean_unsigned_to_nat(7u);
v___x_1815_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1814_);
v___x_1816_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__166));
v___x_1817_ = l_Lean_Syntax_matchesIdent(v___x_1815_, v___x_1816_);
lean_dec(v___x_1815_);
if (v___x_1817_ == 0)
{
lean_object* v___x_1818_; lean_object* v___x_1819_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1818_ = lean_box(0);
v___x_1819_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1819_, 0, v___x_1818_);
lean_ctor_set(v___x_1819_, 1, v_a_1757_);
return v___x_1819_;
}
else
{
lean_object* v___x_1820_; lean_object* v___x_1821_; lean_object* v___x_1822_; uint8_t v___x_1823_; 
v___x_1820_ = lean_unsigned_to_nat(8u);
v___x_1821_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1820_);
v___x_1822_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__181));
v___x_1823_ = l_Lean_Syntax_matchesIdent(v___x_1821_, v___x_1822_);
lean_dec(v___x_1821_);
if (v___x_1823_ == 0)
{
lean_object* v___x_1824_; lean_object* v___x_1825_; 
lean_dec(v___x_1769_);
lean_dec(v___x_1763_);
v___x_1824_ = lean_box(0);
v___x_1825_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1825_, 0, v___x_1824_);
lean_ctor_set(v___x_1825_, 1, v_a_1757_);
return v___x_1825_;
}
else
{
lean_object* v___x_1826_; lean_object* v___x_1827_; lean_object* v___x_1828_; uint8_t v___x_1829_; 
v___x_1826_ = lean_unsigned_to_nat(9u);
v___x_1827_ = l_Lean_Syntax_getArg(v___x_1769_, v___x_1826_);
lean_dec(v___x_1769_);
v___x_1828_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______macroRules____private__TensorEngine__Proofs__MuonBatch__Exec__0__TensorEngine__Programs__GenX__MuonBatch__termRW__1___closed__90));
v___x_1829_ = l_Lean_Syntax_matchesIdent(v___x_1827_, v___x_1828_);
lean_dec(v___x_1827_);
if (v___x_1829_ == 0)
{
lean_object* v___x_1830_; lean_object* v___x_1831_; 
lean_dec(v___x_1763_);
v___x_1830_ = lean_box(0);
v___x_1831_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1831_, 0, v___x_1830_);
lean_ctor_set(v___x_1831_, 1, v_a_1757_);
return v___x_1831_;
}
else
{
lean_object* v_ref_1832_; uint8_t v___x_1833_; lean_object* v___x_1834_; lean_object* v___x_1835_; lean_object* v___x_1836_; lean_object* v___x_1837_; lean_object* v___x_1838_; lean_object* v___x_1839_; 
v_ref_1832_ = l_Lean_replaceRef(v___x_1763_, v_a_1756_);
lean_dec(v___x_1763_);
v___x_1833_ = 0;
v___x_1834_ = l_Lean_SourceInfo_fromRef(v_ref_1832_, v___x_1833_);
lean_dec(v_ref_1832_);
v___x_1835_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__1));
v___x_1836_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_termST___closed__2));
lean_inc(v___x_1834_);
v___x_1837_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1837_, 0, v___x_1834_);
lean_ctor_set(v___x_1837_, 1, v___x_1836_);
v___x_1838_ = l_Lean_Syntax_node1(v___x_1834_, v___x_1835_, v___x_1837_);
v___x_1839_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1839_, 0, v___x_1838_);
lean_ctor_set(v___x_1839_, 1, v_a_1757_);
return v___x_1839_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muState__1___boxed(lean_object* v_x_1840_, lean_object* v_a_1841_, lean_object* v_a_1842_){
_start:
{
lean_object* v_res_1843_; 
v_res_1843_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch___aux__TensorEngine__Proofs__MuonBatch__Exec______unexpand__TensorEngine__Programs__GenX__MuonBatch__muState__1(v_x_1840_, v_a_1841_, v_a_1842_);
lean_dec(v_a_1841_);
return v_res_1843_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg(lean_object* v_x_1844_, lean_object* v_h__1_1845_, lean_object* v_h__2_1846_){
_start:
{
lean_object* v_zero_1847_; uint8_t v_isZero_1848_; 
v_zero_1847_ = lean_unsigned_to_nat(0u);
v_isZero_1848_ = lean_nat_dec_eq(v_x_1844_, v_zero_1847_);
if (v_isZero_1848_ == 1)
{
lean_object* v___x_1849_; lean_object* v___x_1850_; 
lean_dec(v_h__2_1846_);
v___x_1849_ = lean_box(0);
v___x_1850_ = lean_apply_1(v_h__1_1845_, v___x_1849_);
return v___x_1850_;
}
else
{
lean_object* v_one_1851_; lean_object* v_n_1852_; lean_object* v___x_1853_; 
lean_dec(v_h__1_1845_);
v_one_1851_ = lean_unsigned_to_nat(1u);
v_n_1852_ = lean_nat_sub(v_x_1844_, v_one_1851_);
v___x_1853_ = lean_apply_1(v_h__2_1846_, v_n_1852_);
return v___x_1853_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg___boxed(lean_object* v_x_1854_, lean_object* v_h__1_1855_, lean_object* v_h__2_1856_){
_start:
{
lean_object* v_res_1857_; 
v_res_1857_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___redArg(v_x_1854_, v_h__1_1855_, v_h__2_1856_);
lean_dec(v_x_1854_);
return v_res_1857_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter(lean_object* v_motive_1858_, lean_object* v_x_1859_, lean_object* v_h__1_1860_, lean_object* v_h__2_1861_){
_start:
{
lean_object* v_zero_1862_; uint8_t v_isZero_1863_; 
v_zero_1862_ = lean_unsigned_to_nat(0u);
v_isZero_1863_ = lean_nat_dec_eq(v_x_1859_, v_zero_1862_);
if (v_isZero_1863_ == 1)
{
lean_object* v___x_1864_; lean_object* v___x_1865_; 
lean_dec(v_h__2_1861_);
v___x_1864_ = lean_box(0);
v___x_1865_ = lean_apply_1(v_h__1_1860_, v___x_1864_);
return v___x_1865_;
}
else
{
lean_object* v_one_1866_; lean_object* v_n_1867_; lean_object* v___x_1868_; 
lean_dec(v_h__1_1860_);
v_one_1866_ = lean_unsigned_to_nat(1u);
v_n_1867_ = lean_nat_sub(v_x_1859_, v_one_1866_);
v___x_1868_ = lean_apply_1(v_h__2_1861_, v_n_1867_);
return v___x_1868_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter___boxed(lean_object* v_motive_1869_, lean_object* v_x_1870_, lean_object* v_h__1_1871_, lean_object* v_h__2_1872_){
_start:
{
lean_object* v_res_1873_; 
v_res_1873_ = lp_TensorEngine___private_TensorEngine_Proofs_MuonBatch_Exec_0__TensorEngine_Programs_GenX_MuonBatch_muState_match__1_splitter(v_motive_1869_, v_x_1870_, v_h__1_1871_, v_h__2_1872_);
lean_dec(v_x_1870_);
return v_res_1873_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Cols(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Net(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_RowsProg(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Exec(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Cols(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_Net(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_MuonBatch_RowsProg(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
