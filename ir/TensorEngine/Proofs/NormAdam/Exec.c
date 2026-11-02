// Lean compiler output
// Module: TensorEngine.Proofs.NormAdam.Exec
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import TensorEngine.Proofs.NormAdam.Backward public import TensorEngine.Proofs.NormAdam.Congr public import TensorEngine.Proofs.Programs.Adam.Exec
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
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_str___override(lean_object*, lean_object*);
lean_object* l_Lean_Name_num___override(lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr2(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesNull(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesIdent(lean_object*, lean_object*);
lean_object* l_Lean_replaceRef(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr3(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "NormAdam"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(104, 170, 165, 195, 61, 225, 174, 217)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Exec"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__8_value),LEAN_SCALAR_PTR_LITERAL(49, 96, 94, 76, 79, 63, 232, 107)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(116, 96, 181, 5, 212, 144, 10, 204)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__10_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 158, 209, 243, 136, 242, 112, 116)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12_value),LEAN_SCALAR_PTR_LITERAL(184, 155, 38, 29, 255, 144, 238, 149)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__13_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "NormAdamExec"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__14_value),LEAN_SCALAR_PTR_LITERAL(55, 40, 76, 134, 178, 10, 229, 218)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__15_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termAa"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__16_value),LEAN_SCALAR_PTR_LITERAL(205, 192, 157, 201, 133, 103, 182, 236)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Aa"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__18_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__17_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__19_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__20_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__20_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "aA"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__5_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__6;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(236, 225, 61, 209, 91, 224, 181, 167)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__14_value),LEAN_SCALAR_PTR_LITERAL(12, 134, 57, 32, 189, 177, 150, 86)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(231, 118, 253, 91, 129, 108, 22, 252)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "c"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__13_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(38, 183, 255, 58, 84, 31, 100, 5)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(38, 183, 255, 58, 84, 31, 100, 5)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "_@"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(87, 171, 57, 121, 223, 64, 160, 200)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(44, 59, 78, 19, 94, 76, 197, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__19_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__4_value),LEAN_SCALAR_PTR_LITERAL(163, 235, 204, 53, 18, 91, 184, 66)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__20_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(152, 142, 230, 233, 159, 145, 41, 111)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__21_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__8_value),LEAN_SCALAR_PTR_LITERAL(161, 66, 58, 18, 253, 126, 153, 138)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__22_value),((lean_object*)(((size_t)(2065271874) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(113, 178, 72, 221, 115, 19, 166, 89)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__23_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "_hygCtx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__24_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__23_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(146, 91, 210, 42, 202, 235, 30, 143)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__25_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "_hyg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__25_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(62, 139, 50, 72, 47, 207, 132, 118)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__27_value),((lean_object*)(((size_t)(24) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(124, 106, 147, 37, 171, 39, 149, 1)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__28_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__29_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__30_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "T"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__31_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__31_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__31_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__34_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(162, 71, 28, 251, 248, 83, 241, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__35_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(189, 99, 143, 131, 138, 134, 223, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__36_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__4_value),LEAN_SCALAR_PTR_LITERAL(62, 235, 252, 79, 114, 232, 46, 200)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__37_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(9, 3, 247, 106, 48, 165, 226, 236)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__38_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__38_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__8_value),LEAN_SCALAR_PTR_LITERAL(60, 140, 21, 148, 9, 198, 92, 214)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__39_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__39_value),((lean_object*)(((size_t)(2065271874) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(176, 163, 51, 121, 20, 111, 31, 124)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__40 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__40_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__40_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(103, 90, 220, 101, 119, 2, 71, 220)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__41 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__41_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(175, 255, 100, 81, 195, 154, 164, 119)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__42_value),((lean_object*)(((size_t)(25) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(139, 76, 27, 208, 55, 123, 21, 35)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__43_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__43_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__44 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__44_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__44_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__45 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__45_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Ws"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__46_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__49 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__49_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(42, 162, 67, 86, 101, 208, 39, 109)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__50_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__50_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(149, 195, 174, 153, 170, 178, 181, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__51_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__51_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__4_value),LEAN_SCALAR_PTR_LITERAL(134, 74, 193, 79, 195, 154, 222, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__52 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__52_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__52_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(225, 160, 66, 55, 251, 42, 116, 11)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__53_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__8_value),LEAN_SCALAR_PTR_LITERAL(116, 118, 3, 82, 8, 244, 168, 134)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__54_value),((lean_object*)(((size_t)(2065271874) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(24, 189, 240, 70, 127, 252, 119, 50)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__55 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__55_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(223, 136, 121, 206, 173, 97, 222, 204)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__56 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__56_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__56_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(231, 16, 232, 154, 15, 185, 247, 1)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__57 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__57_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__57_value),((lean_object*)(((size_t)(27) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(86, 248, 122, 211, 160, 211, 90, 53)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__58 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__58_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__58_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__59 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__59_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__59_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__60 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__60_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termZz"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__0_value),LEAN_SCALAR_PTR_LITERAL(29, 222, 95, 53, 119, 60, 102, 23)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Zz"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "aZ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(99, 242, 91, 158, 109, 95, 214, 167)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__14_value),LEAN_SCALAR_PTR_LITERAL(12, 134, 57, 32, 189, 177, 150, 86)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(32, 115, 228, 253, 229, 14, 53, 160)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termAa_1"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(210, 93, 127, 179, 188, 207, 11, 80)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__19_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__22_value),((lean_object*)(((size_t)(2065271875) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(131, 137, 177, 221, 177, 207, 33, 127)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__0_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(152, 139, 209, 9, 228, 230, 122, 215)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(188, 244, 149, 89, 117, 55, 68, 169)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__2_value),((lean_object*)(((size_t)(24) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(38, 4, 44, 28, 87, 156, 77, 5)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__39_value),((lean_object*)(((size_t)(2065271875) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(114, 72, 112, 249, 161, 222, 51, 124)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__6_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(253, 131, 72, 250, 237, 221, 36, 219)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(93, 93, 3, 127, 66, 46, 132, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__8_value),((lean_object*)(((size_t)(25) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(113, 247, 10, 207, 91, 142, 208, 98)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__10_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__54_value),((lean_object*)(((size_t)(2065271875) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(10, 159, 161, 131, 152, 240, 233, 246)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(5, 197, 216, 203, 96, 52, 94, 253)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(37, 124, 227, 150, 95, 241, 176, 157)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__14_value),((lean_object*)(((size_t)(27) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(108, 46, 42, 113, 117, 215, 20, 173)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__15_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__16_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__17_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__2___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termZz_1"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(235, 51, 16, 22, 253, 81, 42, 64)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__2___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termSx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__0_value),LEAN_SCALAR_PTR_LITERAL(7, 205, 214, 33, 147, 3, 181, 9)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Sx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "run"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(237, 48, 110, 86, 178, 204, 4, 244)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__14_value),LEAN_SCALAR_PTR_LITERAL(12, 134, 57, 32, 189, 177, 150, 86)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(102, 170, 238, 242, 51, 14, 111, 20)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "c.toCfg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__6_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__7_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__7;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "toCfg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__9_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(38, 183, 255, 58, 84, 31, 100, 5)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__9_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(10, 86, 58, 119, 231, 89, 97, 246)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__10_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__11_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__15_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__18_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__19_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__20_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__21_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__21;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__22_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__22_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__22_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__22_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__14_value),LEAN_SCALAR_PTR_LITERAL(12, 134, 57, 32, 189, 177, 150, 86)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__22_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__23_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "GenX"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__24_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__25_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__25_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__25_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__25_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__25_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__25_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__26_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Finset"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(87, 75, 221, 45, 221, 79, 84, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__28_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__29_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__26_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__30_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__31_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__23_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__31_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__32_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "init"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__33_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__34_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__34;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__33_value),LEAN_SCALAR_PTR_LITERAL(72, 5, 38, 228, 229, 249, 19, 211)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__14_value),LEAN_SCALAR_PTR_LITERAL(12, 134, 57, 32, 189, 177, 150, 86)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__33_value),LEAN_SCALAR_PTR_LITERAL(139, 25, 98, 110, 126, 152, 42, 245)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__36_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__37_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__38_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__39_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__run__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__run__1___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__6(void){
_start:
{
lean_object* v___x_57_; lean_object* v___x_58_; 
v___x_57_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__5));
v___x_58_ = l_String_toRawSubstring_x27(v___x_57_);
return v___x_58_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14(void){
_start:
{
lean_object* v___x_76_; lean_object* v___x_77_; 
v___x_76_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__13));
v___x_77_ = l_String_toRawSubstring_x27(v___x_76_);
return v___x_77_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32(void){
_start:
{
lean_object* v___x_120_; lean_object* v___x_121_; 
v___x_120_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__31));
v___x_121_ = l_String_toRawSubstring_x27(v___x_120_);
return v___x_121_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47(void){
_start:
{
lean_object* v___x_161_; lean_object* v___x_162_; 
v___x_161_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__46));
v___x_162_ = l_String_toRawSubstring_x27(v___x_161_);
return v___x_162_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1(lean_object* v_x_201_, lean_object* v_a_202_, lean_object* v_a_203_){
_start:
{
lean_object* v___x_204_; uint8_t v___x_205_; 
v___x_204_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__17));
v___x_205_ = l_Lean_Syntax_isOfKind(v_x_201_, v___x_204_);
if (v___x_205_ == 0)
{
lean_object* v___x_206_; lean_object* v___x_207_; 
v___x_206_ = lean_box(1);
v___x_207_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_207_, 0, v___x_206_);
lean_ctor_set(v___x_207_, 1, v_a_203_);
return v___x_207_;
}
else
{
lean_object* v_quotContext_208_; lean_object* v_currMacroScope_209_; lean_object* v_ref_210_; uint8_t v___x_211_; lean_object* v___x_212_; lean_object* v___x_213_; lean_object* v___x_214_; lean_object* v___x_215_; lean_object* v___x_216_; lean_object* v___x_217_; lean_object* v___x_218_; lean_object* v___x_219_; lean_object* v___x_220_; lean_object* v___x_221_; lean_object* v___x_222_; lean_object* v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; lean_object* v___x_230_; lean_object* v___x_231_; lean_object* v___x_232_; lean_object* v___x_233_; lean_object* v___x_234_; lean_object* v___x_235_; lean_object* v___x_236_; lean_object* v___x_237_; 
v_quotContext_208_ = lean_ctor_get(v_a_202_, 1);
v_currMacroScope_209_ = lean_ctor_get(v_a_202_, 2);
v_ref_210_ = lean_ctor_get(v_a_202_, 5);
v___x_211_ = 0;
v___x_212_ = l_Lean_SourceInfo_fromRef(v_ref_210_, v___x_211_);
v___x_213_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
v___x_214_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__6);
v___x_215_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__7));
lean_inc_n(v_currMacroScope_209_, 4);
lean_inc_n(v_quotContext_208_, 4);
v___x_216_ = l_Lean_addMacroScope(v_quotContext_208_, v___x_215_, v_currMacroScope_209_);
v___x_217_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__10));
lean_inc_n(v___x_212_, 5);
v___x_218_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_218_, 0, v___x_212_);
lean_ctor_set(v___x_218_, 1, v___x_214_);
lean_ctor_set(v___x_218_, 2, v___x_216_);
lean_ctor_set(v___x_218_, 3, v___x_217_);
v___x_219_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__12));
v___x_220_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14);
v___x_221_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_222_ = l_Lean_addMacroScope(v_quotContext_208_, v___x_221_, v_currMacroScope_209_);
v___x_223_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__30));
v___x_224_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_224_, 0, v___x_212_);
lean_ctor_set(v___x_224_, 1, v___x_220_);
lean_ctor_set(v___x_224_, 2, v___x_222_);
lean_ctor_set(v___x_224_, 3, v___x_223_);
v___x_225_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32);
v___x_226_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_227_ = l_Lean_addMacroScope(v_quotContext_208_, v___x_226_, v_currMacroScope_209_);
v___x_228_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__45));
v___x_229_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_229_, 0, v___x_212_);
lean_ctor_set(v___x_229_, 1, v___x_225_);
lean_ctor_set(v___x_229_, 2, v___x_227_);
lean_ctor_set(v___x_229_, 3, v___x_228_);
v___x_230_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47);
v___x_231_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_232_ = l_Lean_addMacroScope(v_quotContext_208_, v___x_231_, v_currMacroScope_209_);
v___x_233_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__60));
v___x_234_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_234_, 0, v___x_212_);
lean_ctor_set(v___x_234_, 1, v___x_230_);
lean_ctor_set(v___x_234_, 2, v___x_232_);
lean_ctor_set(v___x_234_, 3, v___x_233_);
v___x_235_ = l_Lean_Syntax_node3(v___x_212_, v___x_219_, v___x_224_, v___x_229_, v___x_234_);
v___x_236_ = l_Lean_Syntax_node2(v___x_212_, v___x_213_, v___x_218_, v___x_235_);
v___x_237_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_237_, 0, v___x_236_);
lean_ctor_set(v___x_237_, 1, v_a_203_);
return v___x_237_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___boxed(lean_object* v_x_238_, lean_object* v_a_239_, lean_object* v_a_240_){
_start:
{
lean_object* v_res_241_; 
v_res_241_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1(v_x_238_, v_a_239_, v_a_240_);
lean_dec_ref(v_a_239_);
return v_res_241_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1(lean_object* v_x_245_, lean_object* v_a_246_, lean_object* v_a_247_){
_start:
{
lean_object* v___x_248_; uint8_t v___x_249_; 
v___x_248_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
lean_inc(v_x_245_);
v___x_249_ = l_Lean_Syntax_isOfKind(v_x_245_, v___x_248_);
if (v___x_249_ == 0)
{
lean_object* v___x_250_; lean_object* v___x_251_; 
lean_dec(v_x_245_);
v___x_250_ = lean_box(0);
v___x_251_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_251_, 0, v___x_250_);
lean_ctor_set(v___x_251_, 1, v_a_247_);
return v___x_251_;
}
else
{
lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; uint8_t v___x_255_; 
v___x_252_ = lean_unsigned_to_nat(0u);
v___x_253_ = l_Lean_Syntax_getArg(v_x_245_, v___x_252_);
v___x_254_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__1));
lean_inc(v___x_253_);
v___x_255_ = l_Lean_Syntax_isOfKind(v___x_253_, v___x_254_);
if (v___x_255_ == 0)
{
lean_object* v___x_256_; lean_object* v___x_257_; 
lean_dec(v___x_253_);
lean_dec(v_x_245_);
v___x_256_ = lean_box(0);
v___x_257_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_257_, 0, v___x_256_);
lean_ctor_set(v___x_257_, 1, v_a_247_);
return v___x_257_;
}
else
{
lean_object* v___x_258_; lean_object* v___x_259_; lean_object* v___x_260_; uint8_t v___x_261_; 
v___x_258_ = lean_unsigned_to_nat(1u);
v___x_259_ = l_Lean_Syntax_getArg(v_x_245_, v___x_258_);
lean_dec(v_x_245_);
v___x_260_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_259_);
v___x_261_ = l_Lean_Syntax_matchesNull(v___x_259_, v___x_260_);
if (v___x_261_ == 0)
{
lean_object* v___x_262_; lean_object* v___x_263_; 
lean_dec(v___x_259_);
lean_dec(v___x_253_);
v___x_262_ = lean_box(0);
v___x_263_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_263_, 0, v___x_262_);
lean_ctor_set(v___x_263_, 1, v_a_247_);
return v___x_263_;
}
else
{
lean_object* v___x_264_; lean_object* v___x_265_; uint8_t v___x_266_; 
v___x_264_ = l_Lean_Syntax_getArg(v___x_259_, v___x_252_);
v___x_265_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_266_ = l_Lean_Syntax_matchesIdent(v___x_264_, v___x_265_);
lean_dec(v___x_264_);
if (v___x_266_ == 0)
{
lean_object* v___x_267_; lean_object* v___x_268_; 
lean_dec(v___x_259_);
lean_dec(v___x_253_);
v___x_267_ = lean_box(0);
v___x_268_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_268_, 0, v___x_267_);
lean_ctor_set(v___x_268_, 1, v_a_247_);
return v___x_268_;
}
else
{
lean_object* v___x_269_; lean_object* v___x_270_; uint8_t v___x_271_; 
v___x_269_ = l_Lean_Syntax_getArg(v___x_259_, v___x_258_);
v___x_270_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_271_ = l_Lean_Syntax_matchesIdent(v___x_269_, v___x_270_);
lean_dec(v___x_269_);
if (v___x_271_ == 0)
{
lean_object* v___x_272_; lean_object* v___x_273_; 
lean_dec(v___x_259_);
lean_dec(v___x_253_);
v___x_272_ = lean_box(0);
v___x_273_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_273_, 0, v___x_272_);
lean_ctor_set(v___x_273_, 1, v_a_247_);
return v___x_273_;
}
else
{
lean_object* v___x_274_; lean_object* v___x_275_; lean_object* v___x_276_; uint8_t v___x_277_; 
v___x_274_ = lean_unsigned_to_nat(2u);
v___x_275_ = l_Lean_Syntax_getArg(v___x_259_, v___x_274_);
lean_dec(v___x_259_);
v___x_276_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_277_ = l_Lean_Syntax_matchesIdent(v___x_275_, v___x_276_);
lean_dec(v___x_275_);
if (v___x_277_ == 0)
{
lean_object* v___x_278_; lean_object* v___x_279_; 
lean_dec(v___x_253_);
v___x_278_ = lean_box(0);
v___x_279_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_279_, 0, v___x_278_);
lean_ctor_set(v___x_279_, 1, v_a_247_);
return v___x_279_;
}
else
{
lean_object* v_ref_280_; uint8_t v___x_281_; lean_object* v___x_282_; lean_object* v___x_283_; lean_object* v___x_284_; lean_object* v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; 
v_ref_280_ = l_Lean_replaceRef(v___x_253_, v_a_246_);
lean_dec(v___x_253_);
v___x_281_ = 0;
v___x_282_ = l_Lean_SourceInfo_fromRef(v_ref_280_, v___x_281_);
lean_dec(v_ref_280_);
v___x_283_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__17));
v___x_284_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__18));
lean_inc(v___x_282_);
v___x_285_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_285_, 0, v___x_282_);
lean_ctor_set(v___x_285_, 1, v___x_284_);
v___x_286_ = l_Lean_Syntax_node1(v___x_282_, v___x_283_, v___x_285_);
v___x_287_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_287_, 0, v___x_286_);
lean_ctor_set(v___x_287_, 1, v_a_247_);
return v___x_287_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___boxed(lean_object* v_x_288_, lean_object* v_a_289_, lean_object* v_a_290_){
_start:
{
lean_object* v_res_291_; 
v_res_291_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1(v_x_288_, v_a_289_, v_a_290_);
lean_dec(v_a_289_);
return v_res_291_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__1(void){
_start:
{
lean_object* v___x_305_; lean_object* v___x_306_; 
v___x_305_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__0));
v___x_306_ = l_String_toRawSubstring_x27(v___x_305_);
return v___x_306_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1(lean_object* v_x_320_, lean_object* v_a_321_, lean_object* v_a_322_){
_start:
{
lean_object* v___x_323_; uint8_t v___x_324_; 
v___x_323_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__1));
v___x_324_ = l_Lean_Syntax_isOfKind(v_x_320_, v___x_323_);
if (v___x_324_ == 0)
{
lean_object* v___x_325_; lean_object* v___x_326_; 
v___x_325_ = lean_box(1);
v___x_326_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_326_, 0, v___x_325_);
lean_ctor_set(v___x_326_, 1, v_a_322_);
return v___x_326_;
}
else
{
lean_object* v_quotContext_327_; lean_object* v_currMacroScope_328_; lean_object* v_ref_329_; uint8_t v___x_330_; lean_object* v___x_331_; lean_object* v___x_332_; lean_object* v___x_333_; lean_object* v___x_334_; lean_object* v___x_335_; lean_object* v___x_336_; lean_object* v___x_337_; lean_object* v___x_338_; lean_object* v___x_339_; lean_object* v___x_340_; lean_object* v___x_341_; lean_object* v___x_342_; lean_object* v___x_343_; lean_object* v___x_344_; lean_object* v___x_345_; lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; lean_object* v___x_355_; lean_object* v___x_356_; 
v_quotContext_327_ = lean_ctor_get(v_a_321_, 1);
v_currMacroScope_328_ = lean_ctor_get(v_a_321_, 2);
v_ref_329_ = lean_ctor_get(v_a_321_, 5);
v___x_330_ = 0;
v___x_331_ = l_Lean_SourceInfo_fromRef(v_ref_329_, v___x_330_);
v___x_332_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
v___x_333_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__1);
v___x_334_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__2));
lean_inc_n(v_currMacroScope_328_, 4);
lean_inc_n(v_quotContext_327_, 4);
v___x_335_ = l_Lean_addMacroScope(v_quotContext_327_, v___x_334_, v_currMacroScope_328_);
v___x_336_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__5));
lean_inc_n(v___x_331_, 5);
v___x_337_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_337_, 0, v___x_331_);
lean_ctor_set(v___x_337_, 1, v___x_333_);
lean_ctor_set(v___x_337_, 2, v___x_335_);
lean_ctor_set(v___x_337_, 3, v___x_336_);
v___x_338_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__12));
v___x_339_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14);
v___x_340_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_341_ = l_Lean_addMacroScope(v_quotContext_327_, v___x_340_, v_currMacroScope_328_);
v___x_342_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__30));
v___x_343_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_343_, 0, v___x_331_);
lean_ctor_set(v___x_343_, 1, v___x_339_);
lean_ctor_set(v___x_343_, 2, v___x_341_);
lean_ctor_set(v___x_343_, 3, v___x_342_);
v___x_344_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32);
v___x_345_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_346_ = l_Lean_addMacroScope(v_quotContext_327_, v___x_345_, v_currMacroScope_328_);
v___x_347_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__45));
v___x_348_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_348_, 0, v___x_331_);
lean_ctor_set(v___x_348_, 1, v___x_344_);
lean_ctor_set(v___x_348_, 2, v___x_346_);
lean_ctor_set(v___x_348_, 3, v___x_347_);
v___x_349_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47);
v___x_350_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_351_ = l_Lean_addMacroScope(v_quotContext_327_, v___x_350_, v_currMacroScope_328_);
v___x_352_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__60));
v___x_353_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_353_, 0, v___x_331_);
lean_ctor_set(v___x_353_, 1, v___x_349_);
lean_ctor_set(v___x_353_, 2, v___x_351_);
lean_ctor_set(v___x_353_, 3, v___x_352_);
v___x_354_ = l_Lean_Syntax_node3(v___x_331_, v___x_338_, v___x_343_, v___x_348_, v___x_353_);
v___x_355_ = l_Lean_Syntax_node2(v___x_331_, v___x_332_, v___x_337_, v___x_354_);
v___x_356_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_356_, 0, v___x_355_);
lean_ctor_set(v___x_356_, 1, v_a_322_);
return v___x_356_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___boxed(lean_object* v_x_357_, lean_object* v_a_358_, lean_object* v_a_359_){
_start:
{
lean_object* v_res_360_; 
v_res_360_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1(v_x_357_, v_a_358_, v_a_359_);
lean_dec_ref(v_a_358_);
return v_res_360_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__1(lean_object* v_x_361_, lean_object* v_a_362_, lean_object* v_a_363_){
_start:
{
lean_object* v___x_364_; uint8_t v___x_365_; 
v___x_364_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
lean_inc(v_x_361_);
v___x_365_ = l_Lean_Syntax_isOfKind(v_x_361_, v___x_364_);
if (v___x_365_ == 0)
{
lean_object* v___x_366_; lean_object* v___x_367_; 
lean_dec(v_x_361_);
v___x_366_ = lean_box(0);
v___x_367_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_367_, 0, v___x_366_);
lean_ctor_set(v___x_367_, 1, v_a_363_);
return v___x_367_;
}
else
{
lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_370_; uint8_t v___x_371_; 
v___x_368_ = lean_unsigned_to_nat(0u);
v___x_369_ = l_Lean_Syntax_getArg(v_x_361_, v___x_368_);
v___x_370_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__1));
lean_inc(v___x_369_);
v___x_371_ = l_Lean_Syntax_isOfKind(v___x_369_, v___x_370_);
if (v___x_371_ == 0)
{
lean_object* v___x_372_; lean_object* v___x_373_; 
lean_dec(v___x_369_);
lean_dec(v_x_361_);
v___x_372_ = lean_box(0);
v___x_373_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_373_, 0, v___x_372_);
lean_ctor_set(v___x_373_, 1, v_a_363_);
return v___x_373_;
}
else
{
lean_object* v___x_374_; lean_object* v___x_375_; lean_object* v___x_376_; uint8_t v___x_377_; 
v___x_374_ = lean_unsigned_to_nat(1u);
v___x_375_ = l_Lean_Syntax_getArg(v_x_361_, v___x_374_);
lean_dec(v_x_361_);
v___x_376_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_375_);
v___x_377_ = l_Lean_Syntax_matchesNull(v___x_375_, v___x_376_);
if (v___x_377_ == 0)
{
lean_object* v___x_378_; lean_object* v___x_379_; 
lean_dec(v___x_375_);
lean_dec(v___x_369_);
v___x_378_ = lean_box(0);
v___x_379_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_379_, 0, v___x_378_);
lean_ctor_set(v___x_379_, 1, v_a_363_);
return v___x_379_;
}
else
{
lean_object* v___x_380_; lean_object* v___x_381_; uint8_t v___x_382_; 
v___x_380_ = l_Lean_Syntax_getArg(v___x_375_, v___x_368_);
v___x_381_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_382_ = l_Lean_Syntax_matchesIdent(v___x_380_, v___x_381_);
lean_dec(v___x_380_);
if (v___x_382_ == 0)
{
lean_object* v___x_383_; lean_object* v___x_384_; 
lean_dec(v___x_375_);
lean_dec(v___x_369_);
v___x_383_ = lean_box(0);
v___x_384_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_384_, 0, v___x_383_);
lean_ctor_set(v___x_384_, 1, v_a_363_);
return v___x_384_;
}
else
{
lean_object* v___x_385_; lean_object* v___x_386_; uint8_t v___x_387_; 
v___x_385_ = l_Lean_Syntax_getArg(v___x_375_, v___x_374_);
v___x_386_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_387_ = l_Lean_Syntax_matchesIdent(v___x_385_, v___x_386_);
lean_dec(v___x_385_);
if (v___x_387_ == 0)
{
lean_object* v___x_388_; lean_object* v___x_389_; 
lean_dec(v___x_375_);
lean_dec(v___x_369_);
v___x_388_ = lean_box(0);
v___x_389_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_389_, 0, v___x_388_);
lean_ctor_set(v___x_389_, 1, v_a_363_);
return v___x_389_;
}
else
{
lean_object* v___x_390_; lean_object* v___x_391_; lean_object* v___x_392_; uint8_t v___x_393_; 
v___x_390_ = lean_unsigned_to_nat(2u);
v___x_391_ = l_Lean_Syntax_getArg(v___x_375_, v___x_390_);
lean_dec(v___x_375_);
v___x_392_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_393_ = l_Lean_Syntax_matchesIdent(v___x_391_, v___x_392_);
lean_dec(v___x_391_);
if (v___x_393_ == 0)
{
lean_object* v___x_394_; lean_object* v___x_395_; 
lean_dec(v___x_369_);
v___x_394_ = lean_box(0);
v___x_395_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_395_, 0, v___x_394_);
lean_ctor_set(v___x_395_, 1, v_a_363_);
return v___x_395_;
}
else
{
lean_object* v_ref_396_; uint8_t v___x_397_; lean_object* v___x_398_; lean_object* v___x_399_; lean_object* v___x_400_; lean_object* v___x_401_; lean_object* v___x_402_; lean_object* v___x_403_; 
v_ref_396_ = l_Lean_replaceRef(v___x_369_, v_a_362_);
lean_dec(v___x_369_);
v___x_397_ = 0;
v___x_398_ = l_Lean_SourceInfo_fromRef(v_ref_396_, v___x_397_);
lean_dec(v_ref_396_);
v___x_399_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__1));
v___x_400_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__2));
lean_inc(v___x_398_);
v___x_401_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_401_, 0, v___x_398_);
lean_ctor_set(v___x_401_, 1, v___x_400_);
v___x_402_ = l_Lean_Syntax_node1(v___x_398_, v___x_399_, v___x_401_);
v___x_403_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_403_, 0, v___x_402_);
lean_ctor_set(v___x_403_, 1, v_a_363_);
return v___x_403_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__1___boxed(lean_object* v_x_404_, lean_object* v_a_405_, lean_object* v_a_406_){
_start:
{
lean_object* v_res_407_; 
v_res_407_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__1(v_x_404_, v_a_405_, v_a_406_);
lean_dec(v_a_405_);
return v_res_407_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1(lean_object* v_x_471_, lean_object* v_a_472_, lean_object* v_a_473_){
_start:
{
lean_object* v___x_474_; uint8_t v___x_475_; 
v___x_474_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__1));
v___x_475_ = l_Lean_Syntax_isOfKind(v_x_471_, v___x_474_);
if (v___x_475_ == 0)
{
lean_object* v___x_476_; lean_object* v___x_477_; 
v___x_476_ = lean_box(1);
v___x_477_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_477_, 0, v___x_476_);
lean_ctor_set(v___x_477_, 1, v_a_473_);
return v___x_477_;
}
else
{
lean_object* v_quotContext_478_; lean_object* v_currMacroScope_479_; lean_object* v_ref_480_; uint8_t v___x_481_; lean_object* v___x_482_; lean_object* v___x_483_; lean_object* v___x_484_; lean_object* v___x_485_; lean_object* v___x_486_; lean_object* v___x_487_; lean_object* v___x_488_; lean_object* v___x_489_; lean_object* v___x_490_; lean_object* v___x_491_; lean_object* v___x_492_; lean_object* v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; lean_object* v___x_500_; lean_object* v___x_501_; lean_object* v___x_502_; lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; lean_object* v___x_506_; lean_object* v___x_507_; 
v_quotContext_478_ = lean_ctor_get(v_a_472_, 1);
v_currMacroScope_479_ = lean_ctor_get(v_a_472_, 2);
v_ref_480_ = lean_ctor_get(v_a_472_, 5);
v___x_481_ = 0;
v___x_482_ = l_Lean_SourceInfo_fromRef(v_ref_480_, v___x_481_);
v___x_483_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
v___x_484_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__6);
v___x_485_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__7));
lean_inc_n(v_currMacroScope_479_, 4);
lean_inc_n(v_quotContext_478_, 4);
v___x_486_ = l_Lean_addMacroScope(v_quotContext_478_, v___x_485_, v_currMacroScope_479_);
v___x_487_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__10));
lean_inc_n(v___x_482_, 5);
v___x_488_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_488_, 0, v___x_482_);
lean_ctor_set(v___x_488_, 1, v___x_484_);
lean_ctor_set(v___x_488_, 2, v___x_486_);
lean_ctor_set(v___x_488_, 3, v___x_487_);
v___x_489_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__12));
v___x_490_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14);
v___x_491_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_492_ = l_Lean_addMacroScope(v_quotContext_478_, v___x_491_, v_currMacroScope_479_);
v___x_493_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__5));
v___x_494_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_494_, 0, v___x_482_);
lean_ctor_set(v___x_494_, 1, v___x_490_);
lean_ctor_set(v___x_494_, 2, v___x_492_);
lean_ctor_set(v___x_494_, 3, v___x_493_);
v___x_495_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32);
v___x_496_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_497_ = l_Lean_addMacroScope(v_quotContext_478_, v___x_496_, v_currMacroScope_479_);
v___x_498_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__11));
v___x_499_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_499_, 0, v___x_482_);
lean_ctor_set(v___x_499_, 1, v___x_495_);
lean_ctor_set(v___x_499_, 2, v___x_497_);
lean_ctor_set(v___x_499_, 3, v___x_498_);
v___x_500_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47);
v___x_501_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_502_ = l_Lean_addMacroScope(v_quotContext_478_, v___x_501_, v_currMacroScope_479_);
v___x_503_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__17));
v___x_504_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_504_, 0, v___x_482_);
lean_ctor_set(v___x_504_, 1, v___x_500_);
lean_ctor_set(v___x_504_, 2, v___x_502_);
lean_ctor_set(v___x_504_, 3, v___x_503_);
v___x_505_ = l_Lean_Syntax_node3(v___x_482_, v___x_489_, v___x_494_, v___x_499_, v___x_504_);
v___x_506_ = l_Lean_Syntax_node2(v___x_482_, v___x_483_, v___x_488_, v___x_505_);
v___x_507_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_507_, 0, v___x_506_);
lean_ctor_set(v___x_507_, 1, v_a_473_);
return v___x_507_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___boxed(lean_object* v_x_508_, lean_object* v_a_509_, lean_object* v_a_510_){
_start:
{
lean_object* v_res_511_; 
v_res_511_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1(v_x_508_, v_a_509_, v_a_510_);
lean_dec_ref(v_a_509_);
return v_res_511_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__2(lean_object* v_x_512_, lean_object* v_a_513_, lean_object* v_a_514_){
_start:
{
lean_object* v___x_515_; uint8_t v___x_516_; 
v___x_515_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
lean_inc(v_x_512_);
v___x_516_ = l_Lean_Syntax_isOfKind(v_x_512_, v___x_515_);
if (v___x_516_ == 0)
{
lean_object* v___x_517_; lean_object* v___x_518_; 
lean_dec(v_x_512_);
v___x_517_ = lean_box(0);
v___x_518_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_518_, 0, v___x_517_);
lean_ctor_set(v___x_518_, 1, v_a_514_);
return v___x_518_;
}
else
{
lean_object* v___x_519_; lean_object* v___x_520_; lean_object* v___x_521_; uint8_t v___x_522_; 
v___x_519_ = lean_unsigned_to_nat(0u);
v___x_520_ = l_Lean_Syntax_getArg(v_x_512_, v___x_519_);
v___x_521_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__1));
lean_inc(v___x_520_);
v___x_522_ = l_Lean_Syntax_isOfKind(v___x_520_, v___x_521_);
if (v___x_522_ == 0)
{
lean_object* v___x_523_; lean_object* v___x_524_; 
lean_dec(v___x_520_);
lean_dec(v_x_512_);
v___x_523_ = lean_box(0);
v___x_524_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_524_, 0, v___x_523_);
lean_ctor_set(v___x_524_, 1, v_a_514_);
return v___x_524_;
}
else
{
lean_object* v___x_525_; lean_object* v___x_526_; lean_object* v___x_527_; uint8_t v___x_528_; 
v___x_525_ = lean_unsigned_to_nat(1u);
v___x_526_ = l_Lean_Syntax_getArg(v_x_512_, v___x_525_);
lean_dec(v_x_512_);
v___x_527_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_526_);
v___x_528_ = l_Lean_Syntax_matchesNull(v___x_526_, v___x_527_);
if (v___x_528_ == 0)
{
lean_object* v___x_529_; lean_object* v___x_530_; 
lean_dec(v___x_526_);
lean_dec(v___x_520_);
v___x_529_ = lean_box(0);
v___x_530_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_530_, 0, v___x_529_);
lean_ctor_set(v___x_530_, 1, v_a_514_);
return v___x_530_;
}
else
{
lean_object* v___x_531_; lean_object* v___x_532_; uint8_t v___x_533_; 
v___x_531_ = l_Lean_Syntax_getArg(v___x_526_, v___x_519_);
v___x_532_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_533_ = l_Lean_Syntax_matchesIdent(v___x_531_, v___x_532_);
lean_dec(v___x_531_);
if (v___x_533_ == 0)
{
lean_object* v___x_534_; lean_object* v___x_535_; 
lean_dec(v___x_526_);
lean_dec(v___x_520_);
v___x_534_ = lean_box(0);
v___x_535_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_535_, 0, v___x_534_);
lean_ctor_set(v___x_535_, 1, v_a_514_);
return v___x_535_;
}
else
{
lean_object* v___x_536_; lean_object* v___x_537_; uint8_t v___x_538_; 
v___x_536_ = l_Lean_Syntax_getArg(v___x_526_, v___x_525_);
v___x_537_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_538_ = l_Lean_Syntax_matchesIdent(v___x_536_, v___x_537_);
lean_dec(v___x_536_);
if (v___x_538_ == 0)
{
lean_object* v___x_539_; lean_object* v___x_540_; 
lean_dec(v___x_526_);
lean_dec(v___x_520_);
v___x_539_ = lean_box(0);
v___x_540_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_540_, 0, v___x_539_);
lean_ctor_set(v___x_540_, 1, v_a_514_);
return v___x_540_;
}
else
{
lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; uint8_t v___x_544_; 
v___x_541_ = lean_unsigned_to_nat(2u);
v___x_542_ = l_Lean_Syntax_getArg(v___x_526_, v___x_541_);
lean_dec(v___x_526_);
v___x_543_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_544_ = l_Lean_Syntax_matchesIdent(v___x_542_, v___x_543_);
lean_dec(v___x_542_);
if (v___x_544_ == 0)
{
lean_object* v___x_545_; lean_object* v___x_546_; 
lean_dec(v___x_520_);
v___x_545_ = lean_box(0);
v___x_546_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_546_, 0, v___x_545_);
lean_ctor_set(v___x_546_, 1, v_a_514_);
return v___x_546_;
}
else
{
lean_object* v_ref_547_; uint8_t v___x_548_; lean_object* v___x_549_; lean_object* v___x_550_; lean_object* v___x_551_; lean_object* v___x_552_; lean_object* v___x_553_; lean_object* v___x_554_; 
v_ref_547_ = l_Lean_replaceRef(v___x_520_, v_a_513_);
lean_dec(v___x_520_);
v___x_548_ = 0;
v___x_549_ = l_Lean_SourceInfo_fromRef(v_ref_547_, v___x_548_);
lean_dec(v_ref_547_);
v___x_550_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa__1___closed__1));
v___x_551_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termAa___closed__18));
lean_inc(v___x_549_);
v___x_552_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_552_, 0, v___x_549_);
lean_ctor_set(v___x_552_, 1, v___x_551_);
v___x_553_ = l_Lean_Syntax_node1(v___x_549_, v___x_550_, v___x_552_);
v___x_554_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_554_, 0, v___x_553_);
lean_ctor_set(v___x_554_, 1, v_a_514_);
return v___x_554_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__2___boxed(lean_object* v_x_555_, lean_object* v_a_556_, lean_object* v_a_557_){
_start:
{
lean_object* v_res_558_; 
v_res_558_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__2(v_x_555_, v_a_556_, v_a_557_);
lean_dec(v_a_556_);
return v_res_558_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1__1(lean_object* v_x_568_, lean_object* v_a_569_, lean_object* v_a_570_){
_start:
{
lean_object* v___x_571_; uint8_t v___x_572_; 
v___x_571_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__1));
v___x_572_ = l_Lean_Syntax_isOfKind(v_x_568_, v___x_571_);
if (v___x_572_ == 0)
{
lean_object* v___x_573_; lean_object* v___x_574_; 
v___x_573_ = lean_box(1);
v___x_574_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_574_, 0, v___x_573_);
lean_ctor_set(v___x_574_, 1, v_a_570_);
return v___x_574_;
}
else
{
lean_object* v_quotContext_575_; lean_object* v_currMacroScope_576_; lean_object* v_ref_577_; uint8_t v___x_578_; lean_object* v___x_579_; lean_object* v___x_580_; lean_object* v___x_581_; lean_object* v___x_582_; lean_object* v___x_583_; lean_object* v___x_584_; lean_object* v___x_585_; lean_object* v___x_586_; lean_object* v___x_587_; lean_object* v___x_588_; lean_object* v___x_589_; lean_object* v___x_590_; lean_object* v___x_591_; lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; 
v_quotContext_575_ = lean_ctor_get(v_a_569_, 1);
v_currMacroScope_576_ = lean_ctor_get(v_a_569_, 2);
v_ref_577_ = lean_ctor_get(v_a_569_, 5);
v___x_578_ = 0;
v___x_579_ = l_Lean_SourceInfo_fromRef(v_ref_577_, v___x_578_);
v___x_580_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
v___x_581_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__1);
v___x_582_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__2));
lean_inc_n(v_currMacroScope_576_, 4);
lean_inc_n(v_quotContext_575_, 4);
v___x_583_ = l_Lean_addMacroScope(v_quotContext_575_, v___x_582_, v_currMacroScope_576_);
v___x_584_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1___closed__5));
lean_inc_n(v___x_579_, 5);
v___x_585_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_585_, 0, v___x_579_);
lean_ctor_set(v___x_585_, 1, v___x_581_);
lean_ctor_set(v___x_585_, 2, v___x_583_);
lean_ctor_set(v___x_585_, 3, v___x_584_);
v___x_586_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__12));
v___x_587_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14);
v___x_588_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_589_ = l_Lean_addMacroScope(v_quotContext_575_, v___x_588_, v_currMacroScope_576_);
v___x_590_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__5));
v___x_591_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_591_, 0, v___x_579_);
lean_ctor_set(v___x_591_, 1, v___x_587_);
lean_ctor_set(v___x_591_, 2, v___x_589_);
lean_ctor_set(v___x_591_, 3, v___x_590_);
v___x_592_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32);
v___x_593_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_594_ = l_Lean_addMacroScope(v_quotContext_575_, v___x_593_, v_currMacroScope_576_);
v___x_595_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__11));
v___x_596_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_596_, 0, v___x_579_);
lean_ctor_set(v___x_596_, 1, v___x_592_);
lean_ctor_set(v___x_596_, 2, v___x_594_);
lean_ctor_set(v___x_596_, 3, v___x_595_);
v___x_597_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47);
v___x_598_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_599_ = l_Lean_addMacroScope(v_quotContext_575_, v___x_598_, v_currMacroScope_576_);
v___x_600_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__17));
v___x_601_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_601_, 0, v___x_579_);
lean_ctor_set(v___x_601_, 1, v___x_597_);
lean_ctor_set(v___x_601_, 2, v___x_599_);
lean_ctor_set(v___x_601_, 3, v___x_600_);
v___x_602_ = l_Lean_Syntax_node3(v___x_579_, v___x_586_, v___x_591_, v___x_596_, v___x_601_);
v___x_603_ = l_Lean_Syntax_node2(v___x_579_, v___x_580_, v___x_585_, v___x_602_);
v___x_604_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_604_, 0, v___x_603_);
lean_ctor_set(v___x_604_, 1, v_a_570_);
return v___x_604_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1__1___boxed(lean_object* v_x_605_, lean_object* v_a_606_, lean_object* v_a_607_){
_start:
{
lean_object* v_res_608_; 
v_res_608_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termZz__1__1(v_x_605_, v_a_606_, v_a_607_);
lean_dec_ref(v_a_606_);
return v_res_608_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__2(lean_object* v_x_609_, lean_object* v_a_610_, lean_object* v_a_611_){
_start:
{
lean_object* v___x_612_; uint8_t v___x_613_; 
v___x_612_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
lean_inc(v_x_609_);
v___x_613_ = l_Lean_Syntax_isOfKind(v_x_609_, v___x_612_);
if (v___x_613_ == 0)
{
lean_object* v___x_614_; lean_object* v___x_615_; 
lean_dec(v_x_609_);
v___x_614_ = lean_box(0);
v___x_615_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_615_, 0, v___x_614_);
lean_ctor_set(v___x_615_, 1, v_a_611_);
return v___x_615_;
}
else
{
lean_object* v___x_616_; lean_object* v___x_617_; lean_object* v___x_618_; uint8_t v___x_619_; 
v___x_616_ = lean_unsigned_to_nat(0u);
v___x_617_ = l_Lean_Syntax_getArg(v_x_609_, v___x_616_);
v___x_618_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__1));
lean_inc(v___x_617_);
v___x_619_ = l_Lean_Syntax_isOfKind(v___x_617_, v___x_618_);
if (v___x_619_ == 0)
{
lean_object* v___x_620_; lean_object* v___x_621_; 
lean_dec(v___x_617_);
lean_dec(v_x_609_);
v___x_620_ = lean_box(0);
v___x_621_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_621_, 0, v___x_620_);
lean_ctor_set(v___x_621_, 1, v_a_611_);
return v___x_621_;
}
else
{
lean_object* v___x_622_; lean_object* v___x_623_; lean_object* v___x_624_; uint8_t v___x_625_; 
v___x_622_ = lean_unsigned_to_nat(1u);
v___x_623_ = l_Lean_Syntax_getArg(v_x_609_, v___x_622_);
lean_dec(v_x_609_);
v___x_624_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_623_);
v___x_625_ = l_Lean_Syntax_matchesNull(v___x_623_, v___x_624_);
if (v___x_625_ == 0)
{
lean_object* v___x_626_; lean_object* v___x_627_; 
lean_dec(v___x_623_);
lean_dec(v___x_617_);
v___x_626_ = lean_box(0);
v___x_627_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_627_, 0, v___x_626_);
lean_ctor_set(v___x_627_, 1, v_a_611_);
return v___x_627_;
}
else
{
lean_object* v___x_628_; lean_object* v___x_629_; uint8_t v___x_630_; 
v___x_628_ = l_Lean_Syntax_getArg(v___x_623_, v___x_616_);
v___x_629_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_630_ = l_Lean_Syntax_matchesIdent(v___x_628_, v___x_629_);
lean_dec(v___x_628_);
if (v___x_630_ == 0)
{
lean_object* v___x_631_; lean_object* v___x_632_; 
lean_dec(v___x_623_);
lean_dec(v___x_617_);
v___x_631_ = lean_box(0);
v___x_632_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_632_, 0, v___x_631_);
lean_ctor_set(v___x_632_, 1, v_a_611_);
return v___x_632_;
}
else
{
lean_object* v___x_633_; lean_object* v___x_634_; uint8_t v___x_635_; 
v___x_633_ = l_Lean_Syntax_getArg(v___x_623_, v___x_622_);
v___x_634_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_635_ = l_Lean_Syntax_matchesIdent(v___x_633_, v___x_634_);
lean_dec(v___x_633_);
if (v___x_635_ == 0)
{
lean_object* v___x_636_; lean_object* v___x_637_; 
lean_dec(v___x_623_);
lean_dec(v___x_617_);
v___x_636_ = lean_box(0);
v___x_637_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_637_, 0, v___x_636_);
lean_ctor_set(v___x_637_, 1, v_a_611_);
return v___x_637_;
}
else
{
lean_object* v___x_638_; lean_object* v___x_639_; lean_object* v___x_640_; uint8_t v___x_641_; 
v___x_638_ = lean_unsigned_to_nat(2u);
v___x_639_ = l_Lean_Syntax_getArg(v___x_623_, v___x_638_);
lean_dec(v___x_623_);
v___x_640_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_641_ = l_Lean_Syntax_matchesIdent(v___x_639_, v___x_640_);
lean_dec(v___x_639_);
if (v___x_641_ == 0)
{
lean_object* v___x_642_; lean_object* v___x_643_; 
lean_dec(v___x_617_);
v___x_642_ = lean_box(0);
v___x_643_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_643_, 0, v___x_642_);
lean_ctor_set(v___x_643_, 1, v_a_611_);
return v___x_643_;
}
else
{
lean_object* v_ref_644_; uint8_t v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; lean_object* v___x_650_; lean_object* v___x_651_; 
v_ref_644_ = l_Lean_replaceRef(v___x_617_, v_a_610_);
lean_dec(v___x_617_);
v___x_645_ = 0;
v___x_646_ = l_Lean_SourceInfo_fromRef(v_ref_644_, v___x_645_);
lean_dec(v_ref_644_);
v___x_647_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz__1___closed__1));
v___x_648_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termZz___closed__2));
lean_inc(v___x_646_);
v___x_649_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_649_, 0, v___x_646_);
lean_ctor_set(v___x_649_, 1, v___x_648_);
v___x_650_ = l_Lean_Syntax_node1(v___x_646_, v___x_647_, v___x_649_);
v___x_651_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_651_, 0, v___x_650_);
lean_ctor_set(v___x_651_, 1, v_a_611_);
return v___x_651_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__2___boxed(lean_object* v_x_652_, lean_object* v_a_653_, lean_object* v_a_654_){
_start:
{
lean_object* v_res_655_; 
v_res_655_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aZ__2(v_x_652_, v_a_653_, v_a_654_);
lean_dec(v_a_653_);
return v_res_655_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__1(void){
_start:
{
lean_object* v___x_669_; lean_object* v___x_670_; 
v___x_669_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__0));
v___x_670_ = l_String_toRawSubstring_x27(v___x_669_);
return v___x_670_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__7(void){
_start:
{
lean_object* v___x_685_; lean_object* v___x_686_; 
v___x_685_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__6));
v___x_686_ = l_String_toRawSubstring_x27(v___x_685_);
return v___x_686_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__21(void){
_start:
{
lean_object* v___x_717_; lean_object* v___x_718_; 
v___x_717_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__20));
v___x_718_ = l_String_toRawSubstring_x27(v___x_717_);
return v___x_718_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__34(void){
_start:
{
lean_object* v___x_747_; lean_object* v___x_748_; 
v___x_747_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__33));
v___x_748_ = l_String_toRawSubstring_x27(v___x_747_);
return v___x_748_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1(lean_object* v_x_763_, lean_object* v_a_764_, lean_object* v_a_765_){
_start:
{
lean_object* v___x_766_; lean_object* v___x_767_; uint8_t v___x_768_; 
v___x_766_ = lean_box(0);
v___x_767_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__1));
v___x_768_ = l_Lean_Syntax_isOfKind(v_x_763_, v___x_767_);
if (v___x_768_ == 0)
{
lean_object* v___x_769_; lean_object* v___x_770_; 
v___x_769_ = lean_box(1);
v___x_770_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_770_, 0, v___x_769_);
lean_ctor_set(v___x_770_, 1, v_a_765_);
return v___x_770_;
}
else
{
lean_object* v_quotContext_771_; lean_object* v_currMacroScope_772_; lean_object* v_ref_773_; uint8_t v___x_774_; lean_object* v___x_775_; lean_object* v___x_776_; lean_object* v___x_777_; lean_object* v___x_778_; lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; lean_object* v___x_782_; lean_object* v___x_783_; lean_object* v___x_784_; lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_787_; lean_object* v___x_788_; lean_object* v___x_789_; lean_object* v___x_790_; lean_object* v___x_791_; lean_object* v___x_792_; lean_object* v___x_793_; lean_object* v___x_794_; lean_object* v___x_795_; lean_object* v___x_796_; lean_object* v___x_797_; lean_object* v___x_798_; lean_object* v___x_799_; lean_object* v___x_800_; lean_object* v___x_801_; lean_object* v___x_802_; lean_object* v___x_803_; lean_object* v___x_804_; lean_object* v___x_805_; lean_object* v___x_806_; lean_object* v___x_807_; lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; lean_object* v___x_811_; lean_object* v___x_812_; lean_object* v___x_813_; lean_object* v___x_814_; lean_object* v___x_815_; lean_object* v___x_816_; lean_object* v___x_817_; lean_object* v___x_818_; lean_object* v___x_819_; lean_object* v___x_820_; lean_object* v___x_821_; lean_object* v___x_822_; lean_object* v___x_823_; lean_object* v___x_824_; lean_object* v___x_825_; lean_object* v___x_826_; 
v_quotContext_771_ = lean_ctor_get(v_a_764_, 1);
v_currMacroScope_772_ = lean_ctor_get(v_a_764_, 2);
v_ref_773_ = lean_ctor_get(v_a_764_, 5);
v___x_774_ = 0;
v___x_775_ = l_Lean_SourceInfo_fromRef(v_ref_773_, v___x_774_);
v___x_776_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
v___x_777_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__1);
v___x_778_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__2));
lean_inc_n(v_currMacroScope_772_, 7);
lean_inc_n(v_quotContext_771_, 7);
v___x_779_ = l_Lean_addMacroScope(v_quotContext_771_, v___x_778_, v_currMacroScope_772_);
v___x_780_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__5));
lean_inc_n(v___x_775_, 15);
v___x_781_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_781_, 0, v___x_775_);
lean_ctor_set(v___x_781_, 1, v___x_777_);
lean_ctor_set(v___x_781_, 2, v___x_779_);
lean_ctor_set(v___x_781_, 3, v___x_780_);
v___x_782_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__12));
v___x_783_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__7, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__7_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__7);
v___x_784_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__9));
v___x_785_ = l_Lean_addMacroScope(v_quotContext_771_, v___x_784_, v_currMacroScope_772_);
v___x_786_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__12));
v___x_787_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_787_, 0, v___x_775_);
lean_ctor_set(v___x_787_, 1, v___x_783_);
lean_ctor_set(v___x_787_, 2, v___x_785_);
lean_ctor_set(v___x_787_, 3, v___x_786_);
v___x_788_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__14));
v___x_789_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__16));
v___x_790_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__17));
v___x_791_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_791_, 0, v___x_775_);
lean_ctor_set(v___x_791_, 1, v___x_790_);
v___x_792_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__19));
v___x_793_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__21, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__21_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__21);
v___x_794_ = l_Lean_addMacroScope(v_quotContext_771_, v___x_766_, v_currMacroScope_772_);
v___x_795_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__32));
v___x_796_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_796_, 0, v___x_775_);
lean_ctor_set(v___x_796_, 1, v___x_793_);
lean_ctor_set(v___x_796_, 2, v___x_794_);
lean_ctor_set(v___x_796_, 3, v___x_795_);
v___x_797_ = l_Lean_Syntax_node1(v___x_775_, v___x_792_, v___x_796_);
v___x_798_ = l_Lean_Syntax_node2(v___x_775_, v___x_789_, v___x_791_, v___x_797_);
v___x_799_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__34, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__34_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__34);
v___x_800_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__35));
v___x_801_ = l_Lean_addMacroScope(v_quotContext_771_, v___x_800_, v_currMacroScope_772_);
v___x_802_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__38));
v___x_803_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_803_, 0, v___x_775_);
lean_ctor_set(v___x_803_, 1, v___x_799_);
lean_ctor_set(v___x_803_, 2, v___x_801_);
lean_ctor_set(v___x_803_, 3, v___x_802_);
v___x_804_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__14);
v___x_805_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_806_ = l_Lean_addMacroScope(v_quotContext_771_, v___x_805_, v_currMacroScope_772_);
v___x_807_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__5));
v___x_808_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_808_, 0, v___x_775_);
lean_ctor_set(v___x_808_, 1, v___x_804_);
lean_ctor_set(v___x_808_, 2, v___x_806_);
lean_ctor_set(v___x_808_, 3, v___x_807_);
v___x_809_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__32);
v___x_810_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_811_ = l_Lean_addMacroScope(v_quotContext_771_, v___x_810_, v_currMacroScope_772_);
v___x_812_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__11));
v___x_813_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_813_, 0, v___x_775_);
lean_ctor_set(v___x_813_, 1, v___x_809_);
lean_ctor_set(v___x_813_, 2, v___x_811_);
lean_ctor_set(v___x_813_, 3, v___x_812_);
v___x_814_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__47);
v___x_815_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_816_ = l_Lean_addMacroScope(v_quotContext_771_, v___x_815_, v_currMacroScope_772_);
v___x_817_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1__1___closed__17));
v___x_818_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_818_, 0, v___x_775_);
lean_ctor_set(v___x_818_, 1, v___x_814_);
lean_ctor_set(v___x_818_, 2, v___x_816_);
lean_ctor_set(v___x_818_, 3, v___x_817_);
v___x_819_ = l_Lean_Syntax_node3(v___x_775_, v___x_782_, v___x_808_, v___x_813_, v___x_818_);
v___x_820_ = l_Lean_Syntax_node2(v___x_775_, v___x_776_, v___x_803_, v___x_819_);
v___x_821_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__39));
v___x_822_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_822_, 0, v___x_775_);
lean_ctor_set(v___x_822_, 1, v___x_821_);
v___x_823_ = l_Lean_Syntax_node3(v___x_775_, v___x_788_, v___x_798_, v___x_820_, v___x_822_);
v___x_824_ = l_Lean_Syntax_node2(v___x_775_, v___x_782_, v___x_787_, v___x_823_);
v___x_825_ = l_Lean_Syntax_node2(v___x_775_, v___x_776_, v___x_781_, v___x_824_);
v___x_826_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_826_, 0, v___x_825_);
lean_ctor_set(v___x_826_, 1, v_a_765_);
return v___x_826_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___boxed(lean_object* v_x_827_, lean_object* v_a_828_, lean_object* v_a_829_){
_start:
{
lean_object* v_res_830_; 
v_res_830_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1(v_x_827_, v_a_828_, v_a_829_);
lean_dec_ref(v_a_828_);
return v_res_830_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__run__1(lean_object* v_x_831_, lean_object* v_a_832_, lean_object* v_a_833_){
_start:
{
lean_object* v___x_834_; uint8_t v___x_835_; 
v___x_834_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__4));
lean_inc(v_x_831_);
v___x_835_ = l_Lean_Syntax_isOfKind(v_x_831_, v___x_834_);
if (v___x_835_ == 0)
{
lean_object* v___x_836_; lean_object* v___x_837_; 
lean_dec(v_x_831_);
v___x_836_ = lean_box(0);
v___x_837_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_837_, 0, v___x_836_);
lean_ctor_set(v___x_837_, 1, v_a_833_);
return v___x_837_;
}
else
{
lean_object* v___x_838_; lean_object* v___x_839_; lean_object* v___x_840_; uint8_t v___x_841_; 
v___x_838_ = lean_unsigned_to_nat(0u);
v___x_839_ = l_Lean_Syntax_getArg(v_x_831_, v___x_838_);
v___x_840_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__aA__1___closed__1));
lean_inc(v___x_839_);
v___x_841_ = l_Lean_Syntax_isOfKind(v___x_839_, v___x_840_);
if (v___x_841_ == 0)
{
lean_object* v___x_842_; lean_object* v___x_843_; 
lean_dec(v___x_839_);
lean_dec(v_x_831_);
v___x_842_ = lean_box(0);
v___x_843_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_843_, 0, v___x_842_);
lean_ctor_set(v___x_843_, 1, v_a_833_);
return v___x_843_;
}
else
{
lean_object* v___x_844_; lean_object* v___x_845_; lean_object* v___x_846_; uint8_t v___x_847_; 
v___x_844_ = lean_unsigned_to_nat(1u);
v___x_845_ = l_Lean_Syntax_getArg(v_x_831_, v___x_844_);
lean_dec(v_x_831_);
v___x_846_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_845_);
v___x_847_ = l_Lean_Syntax_matchesNull(v___x_845_, v___x_846_);
if (v___x_847_ == 0)
{
lean_object* v___x_848_; lean_object* v___x_849_; 
lean_dec(v___x_845_);
lean_dec(v___x_839_);
v___x_848_ = lean_box(0);
v___x_849_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_849_, 0, v___x_848_);
lean_ctor_set(v___x_849_, 1, v_a_833_);
return v___x_849_;
}
else
{
lean_object* v___x_850_; lean_object* v___x_851_; uint8_t v___x_852_; 
v___x_850_ = l_Lean_Syntax_getArg(v___x_845_, v___x_838_);
v___x_851_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__9));
v___x_852_ = l_Lean_Syntax_matchesIdent(v___x_850_, v___x_851_);
lean_dec(v___x_850_);
if (v___x_852_ == 0)
{
lean_object* v___x_853_; lean_object* v___x_854_; 
lean_dec(v___x_845_);
lean_dec(v___x_839_);
v___x_853_ = lean_box(0);
v___x_854_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_854_, 0, v___x_853_);
lean_ctor_set(v___x_854_, 1, v_a_833_);
return v___x_854_;
}
else
{
lean_object* v___x_855_; uint8_t v___x_856_; 
v___x_855_ = l_Lean_Syntax_getArg(v___x_845_, v___x_844_);
lean_dec(v___x_845_);
lean_inc(v___x_855_);
v___x_856_ = l_Lean_Syntax_isOfKind(v___x_855_, v___x_834_);
if (v___x_856_ == 0)
{
lean_object* v___x_857_; lean_object* v___x_858_; 
lean_dec(v___x_855_);
lean_dec(v___x_839_);
v___x_857_ = lean_box(0);
v___x_858_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_858_, 0, v___x_857_);
lean_ctor_set(v___x_858_, 1, v_a_833_);
return v___x_858_;
}
else
{
lean_object* v___x_859_; lean_object* v___x_860_; uint8_t v___x_861_; 
v___x_859_ = l_Lean_Syntax_getArg(v___x_855_, v___x_838_);
v___x_860_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termSx__1___closed__35));
v___x_861_ = l_Lean_Syntax_matchesIdent(v___x_859_, v___x_860_);
lean_dec(v___x_859_);
if (v___x_861_ == 0)
{
lean_object* v___x_862_; lean_object* v___x_863_; 
lean_dec(v___x_855_);
lean_dec(v___x_839_);
v___x_862_ = lean_box(0);
v___x_863_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_863_, 0, v___x_862_);
lean_ctor_set(v___x_863_, 1, v_a_833_);
return v___x_863_;
}
else
{
lean_object* v___x_864_; lean_object* v___x_865_; uint8_t v___x_866_; 
v___x_864_ = l_Lean_Syntax_getArg(v___x_855_, v___x_844_);
lean_dec(v___x_855_);
v___x_865_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_864_);
v___x_866_ = l_Lean_Syntax_matchesNull(v___x_864_, v___x_865_);
if (v___x_866_ == 0)
{
lean_object* v___x_867_; lean_object* v___x_868_; 
lean_dec(v___x_864_);
lean_dec(v___x_839_);
v___x_867_ = lean_box(0);
v___x_868_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_868_, 0, v___x_867_);
lean_ctor_set(v___x_868_, 1, v_a_833_);
return v___x_868_;
}
else
{
lean_object* v___x_869_; lean_object* v___x_870_; uint8_t v___x_871_; 
v___x_869_ = l_Lean_Syntax_getArg(v___x_864_, v___x_838_);
v___x_870_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__15));
v___x_871_ = l_Lean_Syntax_matchesIdent(v___x_869_, v___x_870_);
lean_dec(v___x_869_);
if (v___x_871_ == 0)
{
lean_object* v___x_872_; lean_object* v___x_873_; 
lean_dec(v___x_864_);
lean_dec(v___x_839_);
v___x_872_ = lean_box(0);
v___x_873_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_873_, 0, v___x_872_);
lean_ctor_set(v___x_873_, 1, v_a_833_);
return v___x_873_;
}
else
{
lean_object* v___x_874_; lean_object* v___x_875_; uint8_t v___x_876_; 
v___x_874_ = l_Lean_Syntax_getArg(v___x_864_, v___x_844_);
v___x_875_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__33));
v___x_876_ = l_Lean_Syntax_matchesIdent(v___x_874_, v___x_875_);
lean_dec(v___x_874_);
if (v___x_876_ == 0)
{
lean_object* v___x_877_; lean_object* v___x_878_; 
lean_dec(v___x_864_);
lean_dec(v___x_839_);
v___x_877_ = lean_box(0);
v___x_878_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_878_, 0, v___x_877_);
lean_ctor_set(v___x_878_, 1, v_a_833_);
return v___x_878_;
}
else
{
lean_object* v___x_879_; lean_object* v___x_880_; uint8_t v___x_881_; 
v___x_879_ = l_Lean_Syntax_getArg(v___x_864_, v___x_846_);
lean_dec(v___x_864_);
v___x_880_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______macroRules____private__TensorEngine__Proofs__NormAdam__Exec__0__TensorEngine__Programs__NormAdamExec__termAa__1___closed__48));
v___x_881_ = l_Lean_Syntax_matchesIdent(v___x_879_, v___x_880_);
lean_dec(v___x_879_);
if (v___x_881_ == 0)
{
lean_object* v___x_882_; lean_object* v___x_883_; 
lean_dec(v___x_839_);
v___x_882_ = lean_box(0);
v___x_883_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_883_, 0, v___x_882_);
lean_ctor_set(v___x_883_, 1, v_a_833_);
return v___x_883_;
}
else
{
lean_object* v_ref_884_; uint8_t v___x_885_; lean_object* v___x_886_; lean_object* v___x_887_; lean_object* v___x_888_; lean_object* v___x_889_; lean_object* v___x_890_; lean_object* v___x_891_; 
v_ref_884_ = l_Lean_replaceRef(v___x_839_, v_a_832_);
lean_dec(v___x_839_);
v___x_885_ = 0;
v___x_886_ = l_Lean_SourceInfo_fromRef(v_ref_884_, v___x_885_);
lean_dec(v_ref_884_);
v___x_887_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__1));
v___x_888_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec_termSx___closed__2));
lean_inc(v___x_886_);
v___x_889_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_889_, 0, v___x_886_);
lean_ctor_set(v___x_889_, 1, v___x_888_);
v___x_890_ = l_Lean_Syntax_node1(v___x_886_, v___x_887_, v___x_889_);
v___x_891_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_891_, 0, v___x_890_);
lean_ctor_set(v___x_891_, 1, v_a_833_);
return v___x_891_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__run__1___boxed(lean_object* v_x_892_, lean_object* v_a_893_, lean_object* v_a_894_){
_start:
{
lean_object* v_res_895_; 
v_res_895_ = lp_TensorEngine___private_TensorEngine_Proofs_NormAdam_Exec_0__TensorEngine_Programs_NormAdamExec___aux__TensorEngine__Proofs__NormAdam__Exec______unexpand__TensorEngine__Programs__NormAdamExec__run__1(v_x_892_, v_a_893_, v_a_894_);
lean_dec(v_a_893_);
return v_res_895_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Backward(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Congr(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Exec(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Exec(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Backward(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_NormAdam_Congr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Exec(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
