// Lean compiler output
// Module: TensorEngine.Proofs.Programs.Adam.Exec
// Imports: public import Init public meta import Init public import Mathlib.Analysis.Real.Sqrt public import Mathlib.Algebra.BigOperators.Ring.Finset public import TensorEngine.Proofs.Programs.Adam.Congr public import TensorEngine.Proofs.Programs.General.X.MlpNet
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
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesNull(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesIdent(lean_object*, lean_object*);
lean_object* l_Lean_replaceRef(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr3(lean_object*, lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
lean_object* lean_nat_sub(lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(192, 30, 155, 253, 35, 201, 100, 47)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Adam"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__8_value),LEAN_SCALAR_PTR_LITERAL(129, 68, 237, 71, 220, 241, 103, 239)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__9_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Exec"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__9_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__10_value),LEAN_SCALAR_PTR_LITERAL(20, 53, 170, 252, 146, 104, 69, 168)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__11_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(21, 192, 25, 23, 250, 133, 84, 167)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(22, 98, 54, 69, 216, 235, 86, 213)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(105, 212, 252, 242, 154, 200, 95, 0)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__14_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "AdamMlp"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__14_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__15_value),LEAN_SCALAR_PTR_LITERAL(213, 240, 106, 198, 26, 195, 139, 193)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termAa"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__17_value),LEAN_SCALAR_PTR_LITERAL(215, 115, 2, 29, 129, 79, 158, 109)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__18_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Aa"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__19_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__18_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__20_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__21_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__21_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "aA"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__5_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__6;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(236, 225, 61, 209, 91, 224, 181, 167)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__15_value),LEAN_SCALAR_PTR_LITERAL(35, 132, 13, 76, 173, 149, 94, 156)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(116, 28, 78, 251, 10, 48, 136, 211)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "c"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__13_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(38, 183, 255, 58, 84, 31, 100, 5)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(38, 183, 255, 58, 84, 31, 100, 5)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "_@"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(87, 171, 57, 121, 223, 64, 160, 200)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(44, 59, 78, 19, 94, 76, 197, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__19_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__4_value),LEAN_SCALAR_PTR_LITERAL(163, 235, 204, 53, 18, 91, 184, 66)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__20_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(240, 2, 201, 64, 99, 121, 57, 115)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__21_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__8_value),LEAN_SCALAR_PTR_LITERAL(145, 204, 125, 159, 110, 143, 138, 246)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__22_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__10_value),LEAN_SCALAR_PTR_LITERAL(100, 246, 15, 66, 63, 179, 145, 6)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__23_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__23_value),((lean_object*)(((size_t)(2065271874) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(200, 163, 179, 158, 208, 107, 34, 154)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__24_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "_hygCtx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__25_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__24_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(239, 62, 163, 53, 222, 31, 14, 45)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__26_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "_hyg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__26_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(215, 202, 197, 248, 252, 129, 14, 188)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__28_value),((lean_object*)(((size_t)(24) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(201, 127, 49, 15, 58, 157, 179, 162)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__29_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__30_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__31_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "T"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__32_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__32_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__32_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__35_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(162, 71, 28, 251, 248, 83, 241, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__36_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(189, 99, 143, 131, 138, 134, 223, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__37_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__4_value),LEAN_SCALAR_PTR_LITERAL(62, 235, 252, 79, 114, 232, 46, 200)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__38_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__38_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(177, 16, 56, 212, 90, 216, 214, 114)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__39_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__39_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__8_value),LEAN_SCALAR_PTR_LITERAL(60, 34, 59, 89, 129, 0, 243, 141)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__40 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__40_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__40_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__10_value),LEAN_SCALAR_PTR_LITERAL(109, 144, 246, 132, 51, 19, 215, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__41 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__41_value),((lean_object*)(((size_t)(2065271874) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(181, 138, 62, 207, 239, 129, 32, 12)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__42_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(38, 122, 189, 202, 64, 28, 164, 247)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__43_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__43_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(90, 27, 203, 52, 9, 46, 39, 80)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__44 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__44_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__44_value),((lean_object*)(((size_t)(25) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(178, 252, 152, 65, 227, 142, 21, 121)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__45 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__45_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__45_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__46_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__46_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__47 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__47_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Ws"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__48_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__48_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__48_value),LEAN_SCALAR_PTR_LITERAL(31, 154, 54, 135, 49, 180, 249, 62)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__51_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__51_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(42, 162, 67, 86, 101, 208, 39, 109)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__52 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__52_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__52_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(149, 195, 174, 153, 170, 178, 181, 137)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__53_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__53_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__4_value),LEAN_SCALAR_PTR_LITERAL(134, 74, 193, 79, 195, 154, 222, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__54_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(57, 235, 180, 214, 153, 169, 167, 16)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__55 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__55_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__8_value),LEAN_SCALAR_PTR_LITERAL(20, 35, 110, 12, 200, 184, 47, 145)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__56 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__56_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__56_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__10_value),LEAN_SCALAR_PTR_LITERAL(37, 124, 185, 151, 15, 6, 174, 238)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__57 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__57_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__57_value),((lean_object*)(((size_t)(2065271874) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(157, 240, 85, 102, 216, 141, 89, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__58 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__58_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__58_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(30, 162, 255, 35, 10, 247, 105, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__59 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__59_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__59_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(18, 228, 82, 170, 22, 121, 174, 63)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__60 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__60_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__60_value),((lean_object*)(((size_t)(27) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(231, 80, 74, 83, 181, 222, 135, 93)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__61 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__61_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__62 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__62_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__62_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__63_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termZz"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__0_value),LEAN_SCALAR_PTR_LITERAL(231, 123, 230, 97, 124, 154, 107, 247)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Zz"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "aZ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(99, 242, 91, 158, 109, 95, 214, 167)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__15_value),LEAN_SCALAR_PTR_LITERAL(35, 132, 13, 76, 173, 149, 94, 156)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(59, 198, 188, 154, 7, 220, 34, 112)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termAa_1"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(8, 37, 96, 139, 131, 55, 172, 152)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__20_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__23_value),((lean_object*)(((size_t)(2065271875) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(90, 184, 54, 63, 15, 224, 122, 16)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__0_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(245, 217, 162, 186, 117, 152, 255, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(181, 30, 14, 9, 91, 227, 168, 129)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__2_value),((lean_object*)(((size_t)(24) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(19, 255, 209, 129, 121, 35, 202, 250)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__41_value),((lean_object*)(((size_t)(2065271875) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(151, 228, 89, 117, 241, 58, 183, 245)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__6_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(156, 119, 87, 77, 237, 38, 173, 43)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(104, 170, 161, 69, 166, 160, 139, 219)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__8_value),((lean_object*)(((size_t)(25) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(56, 139, 72, 87, 143, 186, 172, 115)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__10_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__57_value),((lean_object*)(((size_t)(2065271875) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(175, 142, 233, 124, 247, 123, 13, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__12_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(164, 159, 177, 98, 240, 203, 196, 41)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(176, 113, 122, 196, 148, 182, 79, 146)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__14_value),((lean_object*)(((size_t)(27) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(221, 116, 23, 10, 181, 160, 115, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__15_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__16_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__17_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__2___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termZz_1"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(97, 203, 18, 237, 215, 38, 139, 97)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__2_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__2_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__2(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__2___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termSx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__0_value),LEAN_SCALAR_PTR_LITERAL(253, 94, 255, 55, 141, 89, 109, 135)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Sx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "run"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(237, 48, 110, 86, 178, 204, 4, 244)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__15_value),LEAN_SCALAR_PTR_LITERAL(35, 132, 13, 76, 173, 149, 94, 156)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(117, 214, 83, 59, 173, 95, 18, 66)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__13_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__14;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__15_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__15_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__15_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__15_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__15_value),LEAN_SCALAR_PTR_LITERAL(35, 132, 13, 76, 173, 149, 94, 156)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__15_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "GenX"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__18_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__18_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__18_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__18_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(76, 152, 85, 61, 175, 146, 221, 113)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__18_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__19_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Finset"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__20_value),LEAN_SCALAR_PTR_LITERAL(87, 75, 221, 45, 221, 79, 84, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__21_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__22_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__23_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__19_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__23_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__24_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__24_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__25_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "init"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__26_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__27_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__27;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(72, 5, 38, 228, 229, 249, 19, 211)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__6_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__15_value),LEAN_SCALAR_PTR_LITERAL(35, 132, 13, 76, 173, 149, 94, 156)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(112, 114, 123, 242, 17, 141, 113, 143)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__29_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__30_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__31_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__32_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__run__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__run__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__6(void){
_start:
{
lean_object* v___x_60_; lean_object* v___x_61_; 
v___x_60_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__5));
v___x_61_ = l_String_toRawSubstring_x27(v___x_60_);
return v___x_61_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14(void){
_start:
{
lean_object* v___x_79_; lean_object* v___x_80_; 
v___x_79_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__13));
v___x_80_ = l_String_toRawSubstring_x27(v___x_79_);
return v___x_80_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33(void){
_start:
{
lean_object* v___x_126_; lean_object* v___x_127_; 
v___x_126_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__32));
v___x_127_ = l_String_toRawSubstring_x27(v___x_126_);
return v___x_127_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49(void){
_start:
{
lean_object* v___x_170_; lean_object* v___x_171_; 
v___x_170_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__48));
v___x_171_ = l_String_toRawSubstring_x27(v___x_170_);
return v___x_171_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1(lean_object* v_x_213_, lean_object* v_a_214_, lean_object* v_a_215_){
_start:
{
lean_object* v___x_216_; uint8_t v___x_217_; 
v___x_216_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__18));
v___x_217_ = l_Lean_Syntax_isOfKind(v_x_213_, v___x_216_);
if (v___x_217_ == 0)
{
lean_object* v___x_218_; lean_object* v___x_219_; 
v___x_218_ = lean_box(1);
v___x_219_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_219_, 0, v___x_218_);
lean_ctor_set(v___x_219_, 1, v_a_215_);
return v___x_219_;
}
else
{
lean_object* v_quotContext_220_; lean_object* v_currMacroScope_221_; lean_object* v_ref_222_; uint8_t v___x_223_; lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_229_; lean_object* v___x_230_; lean_object* v___x_231_; lean_object* v___x_232_; lean_object* v___x_233_; lean_object* v___x_234_; lean_object* v___x_235_; lean_object* v___x_236_; lean_object* v___x_237_; lean_object* v___x_238_; lean_object* v___x_239_; lean_object* v___x_240_; lean_object* v___x_241_; lean_object* v___x_242_; lean_object* v___x_243_; lean_object* v___x_244_; lean_object* v___x_245_; lean_object* v___x_246_; lean_object* v___x_247_; lean_object* v___x_248_; lean_object* v___x_249_; 
v_quotContext_220_ = lean_ctor_get(v_a_214_, 1);
v_currMacroScope_221_ = lean_ctor_get(v_a_214_, 2);
v_ref_222_ = lean_ctor_get(v_a_214_, 5);
v___x_223_ = 0;
v___x_224_ = l_Lean_SourceInfo_fromRef(v_ref_222_, v___x_223_);
v___x_225_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
v___x_226_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__6);
v___x_227_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__7));
lean_inc_n(v_currMacroScope_221_, 4);
lean_inc_n(v_quotContext_220_, 4);
v___x_228_ = l_Lean_addMacroScope(v_quotContext_220_, v___x_227_, v_currMacroScope_221_);
v___x_229_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__10));
lean_inc_n(v___x_224_, 5);
v___x_230_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_230_, 0, v___x_224_);
lean_ctor_set(v___x_230_, 1, v___x_226_);
lean_ctor_set(v___x_230_, 2, v___x_228_);
lean_ctor_set(v___x_230_, 3, v___x_229_);
v___x_231_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__12));
v___x_232_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14);
v___x_233_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_234_ = l_Lean_addMacroScope(v_quotContext_220_, v___x_233_, v_currMacroScope_221_);
v___x_235_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__31));
v___x_236_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_236_, 0, v___x_224_);
lean_ctor_set(v___x_236_, 1, v___x_232_);
lean_ctor_set(v___x_236_, 2, v___x_234_);
lean_ctor_set(v___x_236_, 3, v___x_235_);
v___x_237_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33);
v___x_238_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_239_ = l_Lean_addMacroScope(v_quotContext_220_, v___x_238_, v_currMacroScope_221_);
v___x_240_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__47));
v___x_241_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_241_, 0, v___x_224_);
lean_ctor_set(v___x_241_, 1, v___x_237_);
lean_ctor_set(v___x_241_, 2, v___x_239_);
lean_ctor_set(v___x_241_, 3, v___x_240_);
v___x_242_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49);
v___x_243_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_244_ = l_Lean_addMacroScope(v_quotContext_220_, v___x_243_, v_currMacroScope_221_);
v___x_245_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__63));
v___x_246_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_246_, 0, v___x_224_);
lean_ctor_set(v___x_246_, 1, v___x_242_);
lean_ctor_set(v___x_246_, 2, v___x_244_);
lean_ctor_set(v___x_246_, 3, v___x_245_);
v___x_247_ = l_Lean_Syntax_node3(v___x_224_, v___x_231_, v___x_236_, v___x_241_, v___x_246_);
v___x_248_ = l_Lean_Syntax_node2(v___x_224_, v___x_225_, v___x_230_, v___x_247_);
v___x_249_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_249_, 0, v___x_248_);
lean_ctor_set(v___x_249_, 1, v_a_215_);
return v___x_249_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___boxed(lean_object* v_x_250_, lean_object* v_a_251_, lean_object* v_a_252_){
_start:
{
lean_object* v_res_253_; 
v_res_253_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1(v_x_250_, v_a_251_, v_a_252_);
lean_dec_ref(v_a_251_);
return v_res_253_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1(lean_object* v_x_257_, lean_object* v_a_258_, lean_object* v_a_259_){
_start:
{
lean_object* v___x_260_; uint8_t v___x_261_; 
v___x_260_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
lean_inc(v_x_257_);
v___x_261_ = l_Lean_Syntax_isOfKind(v_x_257_, v___x_260_);
if (v___x_261_ == 0)
{
lean_object* v___x_262_; lean_object* v___x_263_; 
lean_dec(v_x_257_);
v___x_262_ = lean_box(0);
v___x_263_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_263_, 0, v___x_262_);
lean_ctor_set(v___x_263_, 1, v_a_259_);
return v___x_263_;
}
else
{
lean_object* v___x_264_; lean_object* v___x_265_; lean_object* v___x_266_; uint8_t v___x_267_; 
v___x_264_ = lean_unsigned_to_nat(0u);
v___x_265_ = l_Lean_Syntax_getArg(v_x_257_, v___x_264_);
v___x_266_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__1));
lean_inc(v___x_265_);
v___x_267_ = l_Lean_Syntax_isOfKind(v___x_265_, v___x_266_);
if (v___x_267_ == 0)
{
lean_object* v___x_268_; lean_object* v___x_269_; 
lean_dec(v___x_265_);
lean_dec(v_x_257_);
v___x_268_ = lean_box(0);
v___x_269_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_269_, 0, v___x_268_);
lean_ctor_set(v___x_269_, 1, v_a_259_);
return v___x_269_;
}
else
{
lean_object* v___x_270_; lean_object* v___x_271_; lean_object* v___x_272_; uint8_t v___x_273_; 
v___x_270_ = lean_unsigned_to_nat(1u);
v___x_271_ = l_Lean_Syntax_getArg(v_x_257_, v___x_270_);
lean_dec(v_x_257_);
v___x_272_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_271_);
v___x_273_ = l_Lean_Syntax_matchesNull(v___x_271_, v___x_272_);
if (v___x_273_ == 0)
{
lean_object* v___x_274_; lean_object* v___x_275_; 
lean_dec(v___x_271_);
lean_dec(v___x_265_);
v___x_274_ = lean_box(0);
v___x_275_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_275_, 0, v___x_274_);
lean_ctor_set(v___x_275_, 1, v_a_259_);
return v___x_275_;
}
else
{
lean_object* v___x_276_; lean_object* v___x_277_; uint8_t v___x_278_; 
v___x_276_ = l_Lean_Syntax_getArg(v___x_271_, v___x_264_);
v___x_277_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_278_ = l_Lean_Syntax_matchesIdent(v___x_276_, v___x_277_);
lean_dec(v___x_276_);
if (v___x_278_ == 0)
{
lean_object* v___x_279_; lean_object* v___x_280_; 
lean_dec(v___x_271_);
lean_dec(v___x_265_);
v___x_279_ = lean_box(0);
v___x_280_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_280_, 0, v___x_279_);
lean_ctor_set(v___x_280_, 1, v_a_259_);
return v___x_280_;
}
else
{
lean_object* v___x_281_; lean_object* v___x_282_; uint8_t v___x_283_; 
v___x_281_ = l_Lean_Syntax_getArg(v___x_271_, v___x_270_);
v___x_282_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_283_ = l_Lean_Syntax_matchesIdent(v___x_281_, v___x_282_);
lean_dec(v___x_281_);
if (v___x_283_ == 0)
{
lean_object* v___x_284_; lean_object* v___x_285_; 
lean_dec(v___x_271_);
lean_dec(v___x_265_);
v___x_284_ = lean_box(0);
v___x_285_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_285_, 0, v___x_284_);
lean_ctor_set(v___x_285_, 1, v_a_259_);
return v___x_285_;
}
else
{
lean_object* v___x_286_; lean_object* v___x_287_; lean_object* v___x_288_; uint8_t v___x_289_; 
v___x_286_ = lean_unsigned_to_nat(2u);
v___x_287_ = l_Lean_Syntax_getArg(v___x_271_, v___x_286_);
lean_dec(v___x_271_);
v___x_288_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_289_ = l_Lean_Syntax_matchesIdent(v___x_287_, v___x_288_);
lean_dec(v___x_287_);
if (v___x_289_ == 0)
{
lean_object* v___x_290_; lean_object* v___x_291_; 
lean_dec(v___x_265_);
v___x_290_ = lean_box(0);
v___x_291_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_291_, 0, v___x_290_);
lean_ctor_set(v___x_291_, 1, v_a_259_);
return v___x_291_;
}
else
{
lean_object* v_ref_292_; uint8_t v___x_293_; lean_object* v___x_294_; lean_object* v___x_295_; lean_object* v___x_296_; lean_object* v___x_297_; lean_object* v___x_298_; lean_object* v___x_299_; 
v_ref_292_ = l_Lean_replaceRef(v___x_265_, v_a_258_);
lean_dec(v___x_265_);
v___x_293_ = 0;
v___x_294_ = l_Lean_SourceInfo_fromRef(v_ref_292_, v___x_293_);
lean_dec(v_ref_292_);
v___x_295_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__18));
v___x_296_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__19));
lean_inc(v___x_294_);
v___x_297_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_297_, 0, v___x_294_);
lean_ctor_set(v___x_297_, 1, v___x_296_);
v___x_298_ = l_Lean_Syntax_node1(v___x_294_, v___x_295_, v___x_297_);
v___x_299_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_299_, 0, v___x_298_);
lean_ctor_set(v___x_299_, 1, v_a_259_);
return v___x_299_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___boxed(lean_object* v_x_300_, lean_object* v_a_301_, lean_object* v_a_302_){
_start:
{
lean_object* v_res_303_; 
v_res_303_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1(v_x_300_, v_a_301_, v_a_302_);
lean_dec(v_a_301_);
return v_res_303_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__1(void){
_start:
{
lean_object* v___x_317_; lean_object* v___x_318_; 
v___x_317_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__0));
v___x_318_ = l_String_toRawSubstring_x27(v___x_317_);
return v___x_318_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1(lean_object* v_x_332_, lean_object* v_a_333_, lean_object* v_a_334_){
_start:
{
lean_object* v___x_335_; uint8_t v___x_336_; 
v___x_335_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__1));
v___x_336_ = l_Lean_Syntax_isOfKind(v_x_332_, v___x_335_);
if (v___x_336_ == 0)
{
lean_object* v___x_337_; lean_object* v___x_338_; 
v___x_337_ = lean_box(1);
v___x_338_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_338_, 0, v___x_337_);
lean_ctor_set(v___x_338_, 1, v_a_334_);
return v___x_338_;
}
else
{
lean_object* v_quotContext_339_; lean_object* v_currMacroScope_340_; lean_object* v_ref_341_; uint8_t v___x_342_; lean_object* v___x_343_; lean_object* v___x_344_; lean_object* v___x_345_; lean_object* v___x_346_; lean_object* v___x_347_; lean_object* v___x_348_; lean_object* v___x_349_; lean_object* v___x_350_; lean_object* v___x_351_; lean_object* v___x_352_; lean_object* v___x_353_; lean_object* v___x_354_; lean_object* v___x_355_; lean_object* v___x_356_; lean_object* v___x_357_; lean_object* v___x_358_; lean_object* v___x_359_; lean_object* v___x_360_; lean_object* v___x_361_; lean_object* v___x_362_; lean_object* v___x_363_; lean_object* v___x_364_; lean_object* v___x_365_; lean_object* v___x_366_; lean_object* v___x_367_; lean_object* v___x_368_; 
v_quotContext_339_ = lean_ctor_get(v_a_333_, 1);
v_currMacroScope_340_ = lean_ctor_get(v_a_333_, 2);
v_ref_341_ = lean_ctor_get(v_a_333_, 5);
v___x_342_ = 0;
v___x_343_ = l_Lean_SourceInfo_fromRef(v_ref_341_, v___x_342_);
v___x_344_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
v___x_345_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__1);
v___x_346_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__2));
lean_inc_n(v_currMacroScope_340_, 4);
lean_inc_n(v_quotContext_339_, 4);
v___x_347_ = l_Lean_addMacroScope(v_quotContext_339_, v___x_346_, v_currMacroScope_340_);
v___x_348_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__5));
lean_inc_n(v___x_343_, 5);
v___x_349_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_349_, 0, v___x_343_);
lean_ctor_set(v___x_349_, 1, v___x_345_);
lean_ctor_set(v___x_349_, 2, v___x_347_);
lean_ctor_set(v___x_349_, 3, v___x_348_);
v___x_350_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__12));
v___x_351_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14);
v___x_352_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_353_ = l_Lean_addMacroScope(v_quotContext_339_, v___x_352_, v_currMacroScope_340_);
v___x_354_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__31));
v___x_355_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_355_, 0, v___x_343_);
lean_ctor_set(v___x_355_, 1, v___x_351_);
lean_ctor_set(v___x_355_, 2, v___x_353_);
lean_ctor_set(v___x_355_, 3, v___x_354_);
v___x_356_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33);
v___x_357_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_358_ = l_Lean_addMacroScope(v_quotContext_339_, v___x_357_, v_currMacroScope_340_);
v___x_359_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__47));
v___x_360_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_360_, 0, v___x_343_);
lean_ctor_set(v___x_360_, 1, v___x_356_);
lean_ctor_set(v___x_360_, 2, v___x_358_);
lean_ctor_set(v___x_360_, 3, v___x_359_);
v___x_361_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49);
v___x_362_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_363_ = l_Lean_addMacroScope(v_quotContext_339_, v___x_362_, v_currMacroScope_340_);
v___x_364_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__63));
v___x_365_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_365_, 0, v___x_343_);
lean_ctor_set(v___x_365_, 1, v___x_361_);
lean_ctor_set(v___x_365_, 2, v___x_363_);
lean_ctor_set(v___x_365_, 3, v___x_364_);
v___x_366_ = l_Lean_Syntax_node3(v___x_343_, v___x_350_, v___x_355_, v___x_360_, v___x_365_);
v___x_367_ = l_Lean_Syntax_node2(v___x_343_, v___x_344_, v___x_349_, v___x_366_);
v___x_368_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_368_, 0, v___x_367_);
lean_ctor_set(v___x_368_, 1, v_a_334_);
return v___x_368_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___boxed(lean_object* v_x_369_, lean_object* v_a_370_, lean_object* v_a_371_){
_start:
{
lean_object* v_res_372_; 
v_res_372_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1(v_x_369_, v_a_370_, v_a_371_);
lean_dec_ref(v_a_370_);
return v_res_372_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__1(lean_object* v_x_373_, lean_object* v_a_374_, lean_object* v_a_375_){
_start:
{
lean_object* v___x_376_; uint8_t v___x_377_; 
v___x_376_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
lean_inc(v_x_373_);
v___x_377_ = l_Lean_Syntax_isOfKind(v_x_373_, v___x_376_);
if (v___x_377_ == 0)
{
lean_object* v___x_378_; lean_object* v___x_379_; 
lean_dec(v_x_373_);
v___x_378_ = lean_box(0);
v___x_379_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_379_, 0, v___x_378_);
lean_ctor_set(v___x_379_, 1, v_a_375_);
return v___x_379_;
}
else
{
lean_object* v___x_380_; lean_object* v___x_381_; lean_object* v___x_382_; uint8_t v___x_383_; 
v___x_380_ = lean_unsigned_to_nat(0u);
v___x_381_ = l_Lean_Syntax_getArg(v_x_373_, v___x_380_);
v___x_382_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__1));
lean_inc(v___x_381_);
v___x_383_ = l_Lean_Syntax_isOfKind(v___x_381_, v___x_382_);
if (v___x_383_ == 0)
{
lean_object* v___x_384_; lean_object* v___x_385_; 
lean_dec(v___x_381_);
lean_dec(v_x_373_);
v___x_384_ = lean_box(0);
v___x_385_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_385_, 0, v___x_384_);
lean_ctor_set(v___x_385_, 1, v_a_375_);
return v___x_385_;
}
else
{
lean_object* v___x_386_; lean_object* v___x_387_; lean_object* v___x_388_; uint8_t v___x_389_; 
v___x_386_ = lean_unsigned_to_nat(1u);
v___x_387_ = l_Lean_Syntax_getArg(v_x_373_, v___x_386_);
lean_dec(v_x_373_);
v___x_388_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_387_);
v___x_389_ = l_Lean_Syntax_matchesNull(v___x_387_, v___x_388_);
if (v___x_389_ == 0)
{
lean_object* v___x_390_; lean_object* v___x_391_; 
lean_dec(v___x_387_);
lean_dec(v___x_381_);
v___x_390_ = lean_box(0);
v___x_391_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_391_, 0, v___x_390_);
lean_ctor_set(v___x_391_, 1, v_a_375_);
return v___x_391_;
}
else
{
lean_object* v___x_392_; lean_object* v___x_393_; uint8_t v___x_394_; 
v___x_392_ = l_Lean_Syntax_getArg(v___x_387_, v___x_380_);
v___x_393_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_394_ = l_Lean_Syntax_matchesIdent(v___x_392_, v___x_393_);
lean_dec(v___x_392_);
if (v___x_394_ == 0)
{
lean_object* v___x_395_; lean_object* v___x_396_; 
lean_dec(v___x_387_);
lean_dec(v___x_381_);
v___x_395_ = lean_box(0);
v___x_396_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_396_, 0, v___x_395_);
lean_ctor_set(v___x_396_, 1, v_a_375_);
return v___x_396_;
}
else
{
lean_object* v___x_397_; lean_object* v___x_398_; uint8_t v___x_399_; 
v___x_397_ = l_Lean_Syntax_getArg(v___x_387_, v___x_386_);
v___x_398_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_399_ = l_Lean_Syntax_matchesIdent(v___x_397_, v___x_398_);
lean_dec(v___x_397_);
if (v___x_399_ == 0)
{
lean_object* v___x_400_; lean_object* v___x_401_; 
lean_dec(v___x_387_);
lean_dec(v___x_381_);
v___x_400_ = lean_box(0);
v___x_401_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_401_, 0, v___x_400_);
lean_ctor_set(v___x_401_, 1, v_a_375_);
return v___x_401_;
}
else
{
lean_object* v___x_402_; lean_object* v___x_403_; lean_object* v___x_404_; uint8_t v___x_405_; 
v___x_402_ = lean_unsigned_to_nat(2u);
v___x_403_ = l_Lean_Syntax_getArg(v___x_387_, v___x_402_);
lean_dec(v___x_387_);
v___x_404_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_405_ = l_Lean_Syntax_matchesIdent(v___x_403_, v___x_404_);
lean_dec(v___x_403_);
if (v___x_405_ == 0)
{
lean_object* v___x_406_; lean_object* v___x_407_; 
lean_dec(v___x_381_);
v___x_406_ = lean_box(0);
v___x_407_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_407_, 0, v___x_406_);
lean_ctor_set(v___x_407_, 1, v_a_375_);
return v___x_407_;
}
else
{
lean_object* v_ref_408_; uint8_t v___x_409_; lean_object* v___x_410_; lean_object* v___x_411_; lean_object* v___x_412_; lean_object* v___x_413_; lean_object* v___x_414_; lean_object* v___x_415_; 
v_ref_408_ = l_Lean_replaceRef(v___x_381_, v_a_374_);
lean_dec(v___x_381_);
v___x_409_ = 0;
v___x_410_ = l_Lean_SourceInfo_fromRef(v_ref_408_, v___x_409_);
lean_dec(v_ref_408_);
v___x_411_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__1));
v___x_412_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__2));
lean_inc(v___x_410_);
v___x_413_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_413_, 0, v___x_410_);
lean_ctor_set(v___x_413_, 1, v___x_412_);
v___x_414_ = l_Lean_Syntax_node1(v___x_410_, v___x_411_, v___x_413_);
v___x_415_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_415_, 0, v___x_414_);
lean_ctor_set(v___x_415_, 1, v_a_375_);
return v___x_415_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__1___boxed(lean_object* v_x_416_, lean_object* v_a_417_, lean_object* v_a_418_){
_start:
{
lean_object* v_res_419_; 
v_res_419_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__1(v_x_416_, v_a_417_, v_a_418_);
lean_dec(v_a_417_);
return v_res_419_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1(lean_object* v_x_483_, lean_object* v_a_484_, lean_object* v_a_485_){
_start:
{
lean_object* v___x_486_; uint8_t v___x_487_; 
v___x_486_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__1));
v___x_487_ = l_Lean_Syntax_isOfKind(v_x_483_, v___x_486_);
if (v___x_487_ == 0)
{
lean_object* v___x_488_; lean_object* v___x_489_; 
v___x_488_ = lean_box(1);
v___x_489_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_489_, 0, v___x_488_);
lean_ctor_set(v___x_489_, 1, v_a_485_);
return v___x_489_;
}
else
{
lean_object* v_quotContext_490_; lean_object* v_currMacroScope_491_; lean_object* v_ref_492_; uint8_t v___x_493_; lean_object* v___x_494_; lean_object* v___x_495_; lean_object* v___x_496_; lean_object* v___x_497_; lean_object* v___x_498_; lean_object* v___x_499_; lean_object* v___x_500_; lean_object* v___x_501_; lean_object* v___x_502_; lean_object* v___x_503_; lean_object* v___x_504_; lean_object* v___x_505_; lean_object* v___x_506_; lean_object* v___x_507_; lean_object* v___x_508_; lean_object* v___x_509_; lean_object* v___x_510_; lean_object* v___x_511_; lean_object* v___x_512_; lean_object* v___x_513_; lean_object* v___x_514_; lean_object* v___x_515_; lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; lean_object* v___x_519_; 
v_quotContext_490_ = lean_ctor_get(v_a_484_, 1);
v_currMacroScope_491_ = lean_ctor_get(v_a_484_, 2);
v_ref_492_ = lean_ctor_get(v_a_484_, 5);
v___x_493_ = 0;
v___x_494_ = l_Lean_SourceInfo_fromRef(v_ref_492_, v___x_493_);
v___x_495_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
v___x_496_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__6);
v___x_497_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__7));
lean_inc_n(v_currMacroScope_491_, 4);
lean_inc_n(v_quotContext_490_, 4);
v___x_498_ = l_Lean_addMacroScope(v_quotContext_490_, v___x_497_, v_currMacroScope_491_);
v___x_499_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__10));
lean_inc_n(v___x_494_, 5);
v___x_500_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_500_, 0, v___x_494_);
lean_ctor_set(v___x_500_, 1, v___x_496_);
lean_ctor_set(v___x_500_, 2, v___x_498_);
lean_ctor_set(v___x_500_, 3, v___x_499_);
v___x_501_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__12));
v___x_502_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14);
v___x_503_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_504_ = l_Lean_addMacroScope(v_quotContext_490_, v___x_503_, v_currMacroScope_491_);
v___x_505_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__5));
v___x_506_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_506_, 0, v___x_494_);
lean_ctor_set(v___x_506_, 1, v___x_502_);
lean_ctor_set(v___x_506_, 2, v___x_504_);
lean_ctor_set(v___x_506_, 3, v___x_505_);
v___x_507_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33);
v___x_508_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_509_ = l_Lean_addMacroScope(v_quotContext_490_, v___x_508_, v_currMacroScope_491_);
v___x_510_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__11));
v___x_511_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_511_, 0, v___x_494_);
lean_ctor_set(v___x_511_, 1, v___x_507_);
lean_ctor_set(v___x_511_, 2, v___x_509_);
lean_ctor_set(v___x_511_, 3, v___x_510_);
v___x_512_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49);
v___x_513_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_514_ = l_Lean_addMacroScope(v_quotContext_490_, v___x_513_, v_currMacroScope_491_);
v___x_515_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__17));
v___x_516_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_516_, 0, v___x_494_);
lean_ctor_set(v___x_516_, 1, v___x_512_);
lean_ctor_set(v___x_516_, 2, v___x_514_);
lean_ctor_set(v___x_516_, 3, v___x_515_);
v___x_517_ = l_Lean_Syntax_node3(v___x_494_, v___x_501_, v___x_506_, v___x_511_, v___x_516_);
v___x_518_ = l_Lean_Syntax_node2(v___x_494_, v___x_495_, v___x_500_, v___x_517_);
v___x_519_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_519_, 0, v___x_518_);
lean_ctor_set(v___x_519_, 1, v_a_485_);
return v___x_519_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___boxed(lean_object* v_x_520_, lean_object* v_a_521_, lean_object* v_a_522_){
_start:
{
lean_object* v_res_523_; 
v_res_523_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1(v_x_520_, v_a_521_, v_a_522_);
lean_dec_ref(v_a_521_);
return v_res_523_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__2(lean_object* v_x_524_, lean_object* v_a_525_, lean_object* v_a_526_){
_start:
{
lean_object* v___x_527_; uint8_t v___x_528_; 
v___x_527_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
lean_inc(v_x_524_);
v___x_528_ = l_Lean_Syntax_isOfKind(v_x_524_, v___x_527_);
if (v___x_528_ == 0)
{
lean_object* v___x_529_; lean_object* v___x_530_; 
lean_dec(v_x_524_);
v___x_529_ = lean_box(0);
v___x_530_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_530_, 0, v___x_529_);
lean_ctor_set(v___x_530_, 1, v_a_526_);
return v___x_530_;
}
else
{
lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; uint8_t v___x_534_; 
v___x_531_ = lean_unsigned_to_nat(0u);
v___x_532_ = l_Lean_Syntax_getArg(v_x_524_, v___x_531_);
v___x_533_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__1));
lean_inc(v___x_532_);
v___x_534_ = l_Lean_Syntax_isOfKind(v___x_532_, v___x_533_);
if (v___x_534_ == 0)
{
lean_object* v___x_535_; lean_object* v___x_536_; 
lean_dec(v___x_532_);
lean_dec(v_x_524_);
v___x_535_ = lean_box(0);
v___x_536_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_536_, 0, v___x_535_);
lean_ctor_set(v___x_536_, 1, v_a_526_);
return v___x_536_;
}
else
{
lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; uint8_t v___x_540_; 
v___x_537_ = lean_unsigned_to_nat(1u);
v___x_538_ = l_Lean_Syntax_getArg(v_x_524_, v___x_537_);
lean_dec(v_x_524_);
v___x_539_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_538_);
v___x_540_ = l_Lean_Syntax_matchesNull(v___x_538_, v___x_539_);
if (v___x_540_ == 0)
{
lean_object* v___x_541_; lean_object* v___x_542_; 
lean_dec(v___x_538_);
lean_dec(v___x_532_);
v___x_541_ = lean_box(0);
v___x_542_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_542_, 0, v___x_541_);
lean_ctor_set(v___x_542_, 1, v_a_526_);
return v___x_542_;
}
else
{
lean_object* v___x_543_; lean_object* v___x_544_; uint8_t v___x_545_; 
v___x_543_ = l_Lean_Syntax_getArg(v___x_538_, v___x_531_);
v___x_544_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_545_ = l_Lean_Syntax_matchesIdent(v___x_543_, v___x_544_);
lean_dec(v___x_543_);
if (v___x_545_ == 0)
{
lean_object* v___x_546_; lean_object* v___x_547_; 
lean_dec(v___x_538_);
lean_dec(v___x_532_);
v___x_546_ = lean_box(0);
v___x_547_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_547_, 0, v___x_546_);
lean_ctor_set(v___x_547_, 1, v_a_526_);
return v___x_547_;
}
else
{
lean_object* v___x_548_; lean_object* v___x_549_; uint8_t v___x_550_; 
v___x_548_ = l_Lean_Syntax_getArg(v___x_538_, v___x_537_);
v___x_549_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_550_ = l_Lean_Syntax_matchesIdent(v___x_548_, v___x_549_);
lean_dec(v___x_548_);
if (v___x_550_ == 0)
{
lean_object* v___x_551_; lean_object* v___x_552_; 
lean_dec(v___x_538_);
lean_dec(v___x_532_);
v___x_551_ = lean_box(0);
v___x_552_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_552_, 0, v___x_551_);
lean_ctor_set(v___x_552_, 1, v_a_526_);
return v___x_552_;
}
else
{
lean_object* v___x_553_; lean_object* v___x_554_; lean_object* v___x_555_; uint8_t v___x_556_; 
v___x_553_ = lean_unsigned_to_nat(2u);
v___x_554_ = l_Lean_Syntax_getArg(v___x_538_, v___x_553_);
lean_dec(v___x_538_);
v___x_555_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_556_ = l_Lean_Syntax_matchesIdent(v___x_554_, v___x_555_);
lean_dec(v___x_554_);
if (v___x_556_ == 0)
{
lean_object* v___x_557_; lean_object* v___x_558_; 
lean_dec(v___x_532_);
v___x_557_ = lean_box(0);
v___x_558_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_558_, 0, v___x_557_);
lean_ctor_set(v___x_558_, 1, v_a_526_);
return v___x_558_;
}
else
{
lean_object* v_ref_559_; uint8_t v___x_560_; lean_object* v___x_561_; lean_object* v___x_562_; lean_object* v___x_563_; lean_object* v___x_564_; lean_object* v___x_565_; lean_object* v___x_566_; 
v_ref_559_ = l_Lean_replaceRef(v___x_532_, v_a_525_);
lean_dec(v___x_532_);
v___x_560_ = 0;
v___x_561_ = l_Lean_SourceInfo_fromRef(v_ref_559_, v___x_560_);
lean_dec(v_ref_559_);
v___x_562_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa__1___closed__1));
v___x_563_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termAa___closed__19));
lean_inc(v___x_561_);
v___x_564_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_564_, 0, v___x_561_);
lean_ctor_set(v___x_564_, 1, v___x_563_);
v___x_565_ = l_Lean_Syntax_node1(v___x_561_, v___x_562_, v___x_564_);
v___x_566_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_566_, 0, v___x_565_);
lean_ctor_set(v___x_566_, 1, v_a_526_);
return v___x_566_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__2___boxed(lean_object* v_x_567_, lean_object* v_a_568_, lean_object* v_a_569_){
_start:
{
lean_object* v_res_570_; 
v_res_570_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__2(v_x_567_, v_a_568_, v_a_569_);
lean_dec(v_a_568_);
return v_res_570_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1__1(lean_object* v_x_580_, lean_object* v_a_581_, lean_object* v_a_582_){
_start:
{
lean_object* v___x_583_; uint8_t v___x_584_; 
v___x_583_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__1));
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
lean_object* v_quotContext_587_; lean_object* v_currMacroScope_588_; lean_object* v_ref_589_; uint8_t v___x_590_; lean_object* v___x_591_; lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; lean_object* v___x_595_; lean_object* v___x_596_; lean_object* v___x_597_; lean_object* v___x_598_; lean_object* v___x_599_; lean_object* v___x_600_; lean_object* v___x_601_; lean_object* v___x_602_; lean_object* v___x_603_; lean_object* v___x_604_; lean_object* v___x_605_; lean_object* v___x_606_; lean_object* v___x_607_; lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; lean_object* v___x_612_; lean_object* v___x_613_; lean_object* v___x_614_; lean_object* v___x_615_; lean_object* v___x_616_; 
v_quotContext_587_ = lean_ctor_get(v_a_581_, 1);
v_currMacroScope_588_ = lean_ctor_get(v_a_581_, 2);
v_ref_589_ = lean_ctor_get(v_a_581_, 5);
v___x_590_ = 0;
v___x_591_ = l_Lean_SourceInfo_fromRef(v_ref_589_, v___x_590_);
v___x_592_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
v___x_593_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__1);
v___x_594_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__2));
lean_inc_n(v_currMacroScope_588_, 4);
lean_inc_n(v_quotContext_587_, 4);
v___x_595_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_594_, v_currMacroScope_588_);
v___x_596_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1___closed__5));
lean_inc_n(v___x_591_, 5);
v___x_597_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_597_, 0, v___x_591_);
lean_ctor_set(v___x_597_, 1, v___x_593_);
lean_ctor_set(v___x_597_, 2, v___x_595_);
lean_ctor_set(v___x_597_, 3, v___x_596_);
v___x_598_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__12));
v___x_599_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14);
v___x_600_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_601_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_600_, v_currMacroScope_588_);
v___x_602_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__5));
v___x_603_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_603_, 0, v___x_591_);
lean_ctor_set(v___x_603_, 1, v___x_599_);
lean_ctor_set(v___x_603_, 2, v___x_601_);
lean_ctor_set(v___x_603_, 3, v___x_602_);
v___x_604_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33);
v___x_605_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_606_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_605_, v_currMacroScope_588_);
v___x_607_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__11));
v___x_608_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_608_, 0, v___x_591_);
lean_ctor_set(v___x_608_, 1, v___x_604_);
lean_ctor_set(v___x_608_, 2, v___x_606_);
lean_ctor_set(v___x_608_, 3, v___x_607_);
v___x_609_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49);
v___x_610_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_611_ = l_Lean_addMacroScope(v_quotContext_587_, v___x_610_, v_currMacroScope_588_);
v___x_612_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__17));
v___x_613_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_613_, 0, v___x_591_);
lean_ctor_set(v___x_613_, 1, v___x_609_);
lean_ctor_set(v___x_613_, 2, v___x_611_);
lean_ctor_set(v___x_613_, 3, v___x_612_);
v___x_614_ = l_Lean_Syntax_node3(v___x_591_, v___x_598_, v___x_603_, v___x_608_, v___x_613_);
v___x_615_ = l_Lean_Syntax_node2(v___x_591_, v___x_592_, v___x_597_, v___x_614_);
v___x_616_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_616_, 0, v___x_615_);
lean_ctor_set(v___x_616_, 1, v_a_582_);
return v___x_616_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1__1___boxed(lean_object* v_x_617_, lean_object* v_a_618_, lean_object* v_a_619_){
_start:
{
lean_object* v_res_620_; 
v_res_620_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termZz__1__1(v_x_617_, v_a_618_, v_a_619_);
lean_dec_ref(v_a_618_);
return v_res_620_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__2(lean_object* v_x_621_, lean_object* v_a_622_, lean_object* v_a_623_){
_start:
{
lean_object* v___x_624_; uint8_t v___x_625_; 
v___x_624_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
lean_inc(v_x_621_);
v___x_625_ = l_Lean_Syntax_isOfKind(v_x_621_, v___x_624_);
if (v___x_625_ == 0)
{
lean_object* v___x_626_; lean_object* v___x_627_; 
lean_dec(v_x_621_);
v___x_626_ = lean_box(0);
v___x_627_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_627_, 0, v___x_626_);
lean_ctor_set(v___x_627_, 1, v_a_623_);
return v___x_627_;
}
else
{
lean_object* v___x_628_; lean_object* v___x_629_; lean_object* v___x_630_; uint8_t v___x_631_; 
v___x_628_ = lean_unsigned_to_nat(0u);
v___x_629_ = l_Lean_Syntax_getArg(v_x_621_, v___x_628_);
v___x_630_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__1));
lean_inc(v___x_629_);
v___x_631_ = l_Lean_Syntax_isOfKind(v___x_629_, v___x_630_);
if (v___x_631_ == 0)
{
lean_object* v___x_632_; lean_object* v___x_633_; 
lean_dec(v___x_629_);
lean_dec(v_x_621_);
v___x_632_ = lean_box(0);
v___x_633_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_633_, 0, v___x_632_);
lean_ctor_set(v___x_633_, 1, v_a_623_);
return v___x_633_;
}
else
{
lean_object* v___x_634_; lean_object* v___x_635_; lean_object* v___x_636_; uint8_t v___x_637_; 
v___x_634_ = lean_unsigned_to_nat(1u);
v___x_635_ = l_Lean_Syntax_getArg(v_x_621_, v___x_634_);
lean_dec(v_x_621_);
v___x_636_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_635_);
v___x_637_ = l_Lean_Syntax_matchesNull(v___x_635_, v___x_636_);
if (v___x_637_ == 0)
{
lean_object* v___x_638_; lean_object* v___x_639_; 
lean_dec(v___x_635_);
lean_dec(v___x_629_);
v___x_638_ = lean_box(0);
v___x_639_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_639_, 0, v___x_638_);
lean_ctor_set(v___x_639_, 1, v_a_623_);
return v___x_639_;
}
else
{
lean_object* v___x_640_; lean_object* v___x_641_; uint8_t v___x_642_; 
v___x_640_ = l_Lean_Syntax_getArg(v___x_635_, v___x_628_);
v___x_641_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_642_ = l_Lean_Syntax_matchesIdent(v___x_640_, v___x_641_);
lean_dec(v___x_640_);
if (v___x_642_ == 0)
{
lean_object* v___x_643_; lean_object* v___x_644_; 
lean_dec(v___x_635_);
lean_dec(v___x_629_);
v___x_643_ = lean_box(0);
v___x_644_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_644_, 0, v___x_643_);
lean_ctor_set(v___x_644_, 1, v_a_623_);
return v___x_644_;
}
else
{
lean_object* v___x_645_; lean_object* v___x_646_; uint8_t v___x_647_; 
v___x_645_ = l_Lean_Syntax_getArg(v___x_635_, v___x_634_);
v___x_646_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_647_ = l_Lean_Syntax_matchesIdent(v___x_645_, v___x_646_);
lean_dec(v___x_645_);
if (v___x_647_ == 0)
{
lean_object* v___x_648_; lean_object* v___x_649_; 
lean_dec(v___x_635_);
lean_dec(v___x_629_);
v___x_648_ = lean_box(0);
v___x_649_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_649_, 0, v___x_648_);
lean_ctor_set(v___x_649_, 1, v_a_623_);
return v___x_649_;
}
else
{
lean_object* v___x_650_; lean_object* v___x_651_; lean_object* v___x_652_; uint8_t v___x_653_; 
v___x_650_ = lean_unsigned_to_nat(2u);
v___x_651_ = l_Lean_Syntax_getArg(v___x_635_, v___x_650_);
lean_dec(v___x_635_);
v___x_652_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_653_ = l_Lean_Syntax_matchesIdent(v___x_651_, v___x_652_);
lean_dec(v___x_651_);
if (v___x_653_ == 0)
{
lean_object* v___x_654_; lean_object* v___x_655_; 
lean_dec(v___x_629_);
v___x_654_ = lean_box(0);
v___x_655_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_655_, 0, v___x_654_);
lean_ctor_set(v___x_655_, 1, v_a_623_);
return v___x_655_;
}
else
{
lean_object* v_ref_656_; uint8_t v___x_657_; lean_object* v___x_658_; lean_object* v___x_659_; lean_object* v___x_660_; lean_object* v___x_661_; lean_object* v___x_662_; lean_object* v___x_663_; 
v_ref_656_ = l_Lean_replaceRef(v___x_629_, v_a_622_);
lean_dec(v___x_629_);
v___x_657_ = 0;
v___x_658_ = l_Lean_SourceInfo_fromRef(v_ref_656_, v___x_657_);
lean_dec(v_ref_656_);
v___x_659_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz__1___closed__1));
v___x_660_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termZz___closed__2));
lean_inc(v___x_658_);
v___x_661_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_661_, 0, v___x_658_);
lean_ctor_set(v___x_661_, 1, v___x_660_);
v___x_662_ = l_Lean_Syntax_node1(v___x_658_, v___x_659_, v___x_661_);
v___x_663_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_663_, 0, v___x_662_);
lean_ctor_set(v___x_663_, 1, v_a_623_);
return v___x_663_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__2___boxed(lean_object* v_x_664_, lean_object* v_a_665_, lean_object* v_a_666_){
_start:
{
lean_object* v_res_667_; 
v_res_667_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aZ__2(v_x_664_, v_a_665_, v_a_666_);
lean_dec(v_a_665_);
return v_res_667_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__1(void){
_start:
{
lean_object* v___x_681_; lean_object* v___x_682_; 
v___x_681_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__0));
v___x_682_ = l_String_toRawSubstring_x27(v___x_681_);
return v___x_682_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__14(void){
_start:
{
lean_object* v___x_713_; lean_object* v___x_714_; 
v___x_713_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__13));
v___x_714_ = l_String_toRawSubstring_x27(v___x_713_);
return v___x_714_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__27(void){
_start:
{
lean_object* v___x_743_; lean_object* v___x_744_; 
v___x_743_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__26));
v___x_744_ = l_String_toRawSubstring_x27(v___x_743_);
return v___x_744_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1(lean_object* v_x_759_, lean_object* v_a_760_, lean_object* v_a_761_){
_start:
{
lean_object* v___x_762_; lean_object* v___x_763_; uint8_t v___x_764_; 
v___x_762_ = lean_box(0);
v___x_763_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__1));
v___x_764_ = l_Lean_Syntax_isOfKind(v_x_759_, v___x_763_);
if (v___x_764_ == 0)
{
lean_object* v___x_765_; lean_object* v___x_766_; 
v___x_765_ = lean_box(1);
v___x_766_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_766_, 0, v___x_765_);
lean_ctor_set(v___x_766_, 1, v_a_761_);
return v___x_766_;
}
else
{
lean_object* v_quotContext_767_; lean_object* v_currMacroScope_768_; lean_object* v_ref_769_; uint8_t v___x_770_; lean_object* v___x_771_; lean_object* v___x_772_; lean_object* v___x_773_; lean_object* v___x_774_; lean_object* v___x_775_; lean_object* v___x_776_; lean_object* v___x_777_; lean_object* v___x_778_; lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; lean_object* v___x_782_; lean_object* v___x_783_; lean_object* v___x_784_; lean_object* v___x_785_; lean_object* v___x_786_; lean_object* v___x_787_; lean_object* v___x_788_; lean_object* v___x_789_; lean_object* v___x_790_; lean_object* v___x_791_; lean_object* v___x_792_; lean_object* v___x_793_; lean_object* v___x_794_; lean_object* v___x_795_; lean_object* v___x_796_; lean_object* v___x_797_; lean_object* v___x_798_; lean_object* v___x_799_; lean_object* v___x_800_; lean_object* v___x_801_; lean_object* v___x_802_; lean_object* v___x_803_; lean_object* v___x_804_; lean_object* v___x_805_; lean_object* v___x_806_; lean_object* v___x_807_; lean_object* v___x_808_; lean_object* v___x_809_; lean_object* v___x_810_; lean_object* v___x_811_; lean_object* v___x_812_; lean_object* v___x_813_; lean_object* v___x_814_; lean_object* v___x_815_; lean_object* v___x_816_; lean_object* v___x_817_; 
v_quotContext_767_ = lean_ctor_get(v_a_760_, 1);
v_currMacroScope_768_ = lean_ctor_get(v_a_760_, 2);
v_ref_769_ = lean_ctor_get(v_a_760_, 5);
v___x_770_ = 0;
v___x_771_ = l_Lean_SourceInfo_fromRef(v_ref_769_, v___x_770_);
v___x_772_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
v___x_773_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__1);
v___x_774_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__2));
lean_inc_n(v_currMacroScope_768_, 6);
lean_inc_n(v_quotContext_767_, 6);
v___x_775_ = l_Lean_addMacroScope(v_quotContext_767_, v___x_774_, v_currMacroScope_768_);
v___x_776_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__5));
lean_inc_n(v___x_771_, 14);
v___x_777_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_777_, 0, v___x_771_);
lean_ctor_set(v___x_777_, 1, v___x_773_);
lean_ctor_set(v___x_777_, 2, v___x_775_);
lean_ctor_set(v___x_777_, 3, v___x_776_);
v___x_778_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__12));
v___x_779_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__14);
v___x_780_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_781_ = l_Lean_addMacroScope(v_quotContext_767_, v___x_780_, v_currMacroScope_768_);
v___x_782_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__5));
v___x_783_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_783_, 0, v___x_771_);
lean_ctor_set(v___x_783_, 1, v___x_779_);
lean_ctor_set(v___x_783_, 2, v___x_781_);
lean_ctor_set(v___x_783_, 3, v___x_782_);
v___x_784_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__7));
v___x_785_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__9));
v___x_786_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__10));
v___x_787_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_787_, 0, v___x_771_);
lean_ctor_set(v___x_787_, 1, v___x_786_);
v___x_788_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__12));
v___x_789_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__14);
v___x_790_ = l_Lean_addMacroScope(v_quotContext_767_, v___x_762_, v_currMacroScope_768_);
v___x_791_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__25));
v___x_792_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_792_, 0, v___x_771_);
lean_ctor_set(v___x_792_, 1, v___x_789_);
lean_ctor_set(v___x_792_, 2, v___x_790_);
lean_ctor_set(v___x_792_, 3, v___x_791_);
v___x_793_ = l_Lean_Syntax_node1(v___x_771_, v___x_788_, v___x_792_);
v___x_794_ = l_Lean_Syntax_node2(v___x_771_, v___x_785_, v___x_787_, v___x_793_);
v___x_795_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__27, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__27_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__27);
v___x_796_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__28));
v___x_797_ = l_Lean_addMacroScope(v_quotContext_767_, v___x_796_, v_currMacroScope_768_);
v___x_798_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__31));
v___x_799_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_799_, 0, v___x_771_);
lean_ctor_set(v___x_799_, 1, v___x_795_);
lean_ctor_set(v___x_799_, 2, v___x_797_);
lean_ctor_set(v___x_799_, 3, v___x_798_);
v___x_800_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__33);
v___x_801_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_802_ = l_Lean_addMacroScope(v_quotContext_767_, v___x_801_, v_currMacroScope_768_);
v___x_803_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__11));
v___x_804_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_804_, 0, v___x_771_);
lean_ctor_set(v___x_804_, 1, v___x_800_);
lean_ctor_set(v___x_804_, 2, v___x_802_);
lean_ctor_set(v___x_804_, 3, v___x_803_);
v___x_805_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49, &lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__49);
v___x_806_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_807_ = l_Lean_addMacroScope(v_quotContext_767_, v___x_806_, v_currMacroScope_768_);
v___x_808_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1__1___closed__17));
v___x_809_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_809_, 0, v___x_771_);
lean_ctor_set(v___x_809_, 1, v___x_805_);
lean_ctor_set(v___x_809_, 2, v___x_807_);
lean_ctor_set(v___x_809_, 3, v___x_808_);
lean_inc_ref(v___x_783_);
v___x_810_ = l_Lean_Syntax_node3(v___x_771_, v___x_778_, v___x_783_, v___x_804_, v___x_809_);
v___x_811_ = l_Lean_Syntax_node2(v___x_771_, v___x_772_, v___x_799_, v___x_810_);
v___x_812_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__32));
v___x_813_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_813_, 0, v___x_771_);
lean_ctor_set(v___x_813_, 1, v___x_812_);
v___x_814_ = l_Lean_Syntax_node3(v___x_771_, v___x_784_, v___x_794_, v___x_811_, v___x_813_);
v___x_815_ = l_Lean_Syntax_node2(v___x_771_, v___x_778_, v___x_783_, v___x_814_);
v___x_816_ = l_Lean_Syntax_node2(v___x_771_, v___x_772_, v___x_777_, v___x_815_);
v___x_817_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_817_, 0, v___x_816_);
lean_ctor_set(v___x_817_, 1, v_a_761_);
return v___x_817_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___boxed(lean_object* v_x_818_, lean_object* v_a_819_, lean_object* v_a_820_){
_start:
{
lean_object* v_res_821_; 
v_res_821_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1(v_x_818_, v_a_819_, v_a_820_);
lean_dec_ref(v_a_819_);
return v_res_821_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__run__1(lean_object* v_x_822_, lean_object* v_a_823_, lean_object* v_a_824_){
_start:
{
lean_object* v___x_825_; uint8_t v___x_826_; 
v___x_825_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__4));
lean_inc(v_x_822_);
v___x_826_ = l_Lean_Syntax_isOfKind(v_x_822_, v___x_825_);
if (v___x_826_ == 0)
{
lean_object* v___x_827_; lean_object* v___x_828_; 
lean_dec(v_x_822_);
v___x_827_ = lean_box(0);
v___x_828_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_828_, 0, v___x_827_);
lean_ctor_set(v___x_828_, 1, v_a_824_);
return v___x_828_;
}
else
{
lean_object* v___x_829_; lean_object* v___x_830_; lean_object* v___x_831_; uint8_t v___x_832_; 
v___x_829_ = lean_unsigned_to_nat(0u);
v___x_830_ = l_Lean_Syntax_getArg(v_x_822_, v___x_829_);
v___x_831_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__aA__1___closed__1));
lean_inc(v___x_830_);
v___x_832_ = l_Lean_Syntax_isOfKind(v___x_830_, v___x_831_);
if (v___x_832_ == 0)
{
lean_object* v___x_833_; lean_object* v___x_834_; 
lean_dec(v___x_830_);
lean_dec(v_x_822_);
v___x_833_ = lean_box(0);
v___x_834_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_834_, 0, v___x_833_);
lean_ctor_set(v___x_834_, 1, v_a_824_);
return v___x_834_;
}
else
{
lean_object* v___x_835_; lean_object* v___x_836_; lean_object* v___x_837_; uint8_t v___x_838_; 
v___x_835_ = lean_unsigned_to_nat(1u);
v___x_836_ = l_Lean_Syntax_getArg(v_x_822_, v___x_835_);
lean_dec(v_x_822_);
v___x_837_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_836_);
v___x_838_ = l_Lean_Syntax_matchesNull(v___x_836_, v___x_837_);
if (v___x_838_ == 0)
{
lean_object* v___x_839_; lean_object* v___x_840_; 
lean_dec(v___x_836_);
lean_dec(v___x_830_);
v___x_839_ = lean_box(0);
v___x_840_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_840_, 0, v___x_839_);
lean_ctor_set(v___x_840_, 1, v_a_824_);
return v___x_840_;
}
else
{
lean_object* v___x_841_; lean_object* v___x_842_; uint8_t v___x_843_; 
v___x_841_ = l_Lean_Syntax_getArg(v___x_836_, v___x_829_);
v___x_842_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__15));
v___x_843_ = l_Lean_Syntax_matchesIdent(v___x_841_, v___x_842_);
lean_dec(v___x_841_);
if (v___x_843_ == 0)
{
lean_object* v___x_844_; lean_object* v___x_845_; 
lean_dec(v___x_836_);
lean_dec(v___x_830_);
v___x_844_ = lean_box(0);
v___x_845_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_845_, 0, v___x_844_);
lean_ctor_set(v___x_845_, 1, v_a_824_);
return v___x_845_;
}
else
{
lean_object* v___x_846_; uint8_t v___x_847_; 
v___x_846_ = l_Lean_Syntax_getArg(v___x_836_, v___x_835_);
lean_dec(v___x_836_);
lean_inc(v___x_846_);
v___x_847_ = l_Lean_Syntax_isOfKind(v___x_846_, v___x_825_);
if (v___x_847_ == 0)
{
lean_object* v___x_848_; lean_object* v___x_849_; 
lean_dec(v___x_846_);
lean_dec(v___x_830_);
v___x_848_ = lean_box(0);
v___x_849_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_849_, 0, v___x_848_);
lean_ctor_set(v___x_849_, 1, v_a_824_);
return v___x_849_;
}
else
{
lean_object* v___x_850_; lean_object* v___x_851_; uint8_t v___x_852_; 
v___x_850_ = l_Lean_Syntax_getArg(v___x_846_, v___x_829_);
v___x_851_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termSx__1___closed__28));
v___x_852_ = l_Lean_Syntax_matchesIdent(v___x_850_, v___x_851_);
lean_dec(v___x_850_);
if (v___x_852_ == 0)
{
lean_object* v___x_853_; lean_object* v___x_854_; 
lean_dec(v___x_846_);
lean_dec(v___x_830_);
v___x_853_ = lean_box(0);
v___x_854_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_854_, 0, v___x_853_);
lean_ctor_set(v___x_854_, 1, v_a_824_);
return v___x_854_;
}
else
{
lean_object* v___x_855_; lean_object* v___x_856_; uint8_t v___x_857_; 
v___x_855_ = l_Lean_Syntax_getArg(v___x_846_, v___x_835_);
lean_dec(v___x_846_);
v___x_856_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_855_);
v___x_857_ = l_Lean_Syntax_matchesNull(v___x_855_, v___x_856_);
if (v___x_857_ == 0)
{
lean_object* v___x_858_; lean_object* v___x_859_; 
lean_dec(v___x_855_);
lean_dec(v___x_830_);
v___x_858_ = lean_box(0);
v___x_859_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_859_, 0, v___x_858_);
lean_ctor_set(v___x_859_, 1, v_a_824_);
return v___x_859_;
}
else
{
lean_object* v___x_860_; uint8_t v___x_861_; 
v___x_860_ = l_Lean_Syntax_getArg(v___x_855_, v___x_829_);
v___x_861_ = l_Lean_Syntax_matchesIdent(v___x_860_, v___x_842_);
lean_dec(v___x_860_);
if (v___x_861_ == 0)
{
lean_object* v___x_862_; lean_object* v___x_863_; 
lean_dec(v___x_855_);
lean_dec(v___x_830_);
v___x_862_ = lean_box(0);
v___x_863_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_863_, 0, v___x_862_);
lean_ctor_set(v___x_863_, 1, v_a_824_);
return v___x_863_;
}
else
{
lean_object* v___x_864_; lean_object* v___x_865_; uint8_t v___x_866_; 
v___x_864_ = l_Lean_Syntax_getArg(v___x_855_, v___x_835_);
v___x_865_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__34));
v___x_866_ = l_Lean_Syntax_matchesIdent(v___x_864_, v___x_865_);
lean_dec(v___x_864_);
if (v___x_866_ == 0)
{
lean_object* v___x_867_; lean_object* v___x_868_; 
lean_dec(v___x_855_);
lean_dec(v___x_830_);
v___x_867_ = lean_box(0);
v___x_868_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_868_, 0, v___x_867_);
lean_ctor_set(v___x_868_, 1, v_a_824_);
return v___x_868_;
}
else
{
lean_object* v___x_869_; lean_object* v___x_870_; uint8_t v___x_871_; 
v___x_869_ = l_Lean_Syntax_getArg(v___x_855_, v___x_837_);
lean_dec(v___x_855_);
v___x_870_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______macroRules____private__TensorEngine__Proofs__Programs__Adam__Exec__0__TensorEngine__Programs__AdamMlp__termAa__1___closed__50));
v___x_871_ = l_Lean_Syntax_matchesIdent(v___x_869_, v___x_870_);
lean_dec(v___x_869_);
if (v___x_871_ == 0)
{
lean_object* v___x_872_; lean_object* v___x_873_; 
lean_dec(v___x_830_);
v___x_872_ = lean_box(0);
v___x_873_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_873_, 0, v___x_872_);
lean_ctor_set(v___x_873_, 1, v_a_824_);
return v___x_873_;
}
else
{
lean_object* v_ref_874_; uint8_t v___x_875_; lean_object* v___x_876_; lean_object* v___x_877_; lean_object* v___x_878_; lean_object* v___x_879_; lean_object* v___x_880_; lean_object* v___x_881_; 
v_ref_874_ = l_Lean_replaceRef(v___x_830_, v_a_823_);
lean_dec(v___x_830_);
v___x_875_ = 0;
v___x_876_ = l_Lean_SourceInfo_fromRef(v_ref_874_, v___x_875_);
lean_dec(v_ref_874_);
v___x_877_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__1));
v___x_878_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_termSx___closed__2));
lean_inc(v___x_876_);
v___x_879_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_879_, 0, v___x_876_);
lean_ctor_set(v___x_879_, 1, v___x_878_);
v___x_880_ = l_Lean_Syntax_node1(v___x_876_, v___x_877_, v___x_879_);
v___x_881_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_881_, 0, v___x_880_);
lean_ctor_set(v___x_881_, 1, v_a_824_);
return v___x_881_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__run__1___boxed(lean_object* v_x_882_, lean_object* v_a_883_, lean_object* v_a_884_){
_start:
{
lean_object* v_res_885_; 
v_res_885_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp___aux__TensorEngine__Proofs__Programs__Adam__Exec______unexpand__TensorEngine__Programs__AdamMlp__run__1(v_x_882_, v_a_883_, v_a_884_);
lean_dec(v_a_883_);
return v_res_885_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg(lean_object* v_x_886_, lean_object* v_h__1_887_, lean_object* v_h__2_888_){
_start:
{
lean_object* v_zero_889_; uint8_t v_isZero_890_; 
v_zero_889_ = lean_unsigned_to_nat(0u);
v_isZero_890_ = lean_nat_dec_eq(v_x_886_, v_zero_889_);
if (v_isZero_890_ == 1)
{
lean_object* v___x_891_; lean_object* v___x_892_; 
lean_dec(v_h__2_888_);
v___x_891_ = lean_box(0);
v___x_892_ = lean_apply_1(v_h__1_887_, v___x_891_);
return v___x_892_;
}
else
{
lean_object* v_one_893_; lean_object* v_n_894_; lean_object* v___x_895_; 
lean_dec(v_h__1_887_);
v_one_893_ = lean_unsigned_to_nat(1u);
v_n_894_ = lean_nat_sub(v_x_886_, v_one_893_);
v___x_895_ = lean_apply_1(v_h__2_888_, v_n_894_);
return v___x_895_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg___boxed(lean_object* v_x_896_, lean_object* v_h__1_897_, lean_object* v_h__2_898_){
_start:
{
lean_object* v_res_899_; 
v_res_899_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___redArg(v_x_896_, v_h__1_897_, v_h__2_898_);
lean_dec(v_x_896_);
return v_res_899_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter(lean_object* v_motive_900_, lean_object* v_x_901_, lean_object* v_h__1_902_, lean_object* v_h__2_903_){
_start:
{
lean_object* v_zero_904_; uint8_t v_isZero_905_; 
v_zero_904_ = lean_unsigned_to_nat(0u);
v_isZero_905_ = lean_nat_dec_eq(v_x_901_, v_zero_904_);
if (v_isZero_905_ == 1)
{
lean_object* v___x_906_; lean_object* v___x_907_; 
lean_dec(v_h__2_903_);
v___x_906_ = lean_box(0);
v___x_907_ = lean_apply_1(v_h__1_902_, v___x_906_);
return v___x_907_;
}
else
{
lean_object* v_one_908_; lean_object* v_n_909_; lean_object* v___x_910_; 
lean_dec(v_h__1_902_);
v_one_908_ = lean_unsigned_to_nat(1u);
v_n_909_ = lean_nat_sub(v_x_901_, v_one_908_);
v___x_910_ = lean_apply_1(v_h__2_903_, v_n_909_);
return v___x_910_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter___boxed(lean_object* v_motive_911_, lean_object* v_x_912_, lean_object* v_h__1_913_, lean_object* v_h__2_914_){
_start:
{
lean_object* v_res_915_; 
v_res_915_ = lp_TensorEngine___private_TensorEngine_Proofs_Programs_Adam_Exec_0__TensorEngine_Programs_AdamMlp_h1_match__1_splitter(v_motive_911_, v_x_912_, v_h__1_913_, v_h__2_914_);
lean_dec(v_x_912_);
return v_res_915_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Analysis_Real_Sqrt(uint8_t builtin);
lean_object* initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Congr(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpNet(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Exec(uint8_t builtin) {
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
res = initialize_mathlib_Mathlib_Algebra_BigOperators_Ring_Finset(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_Adam_Congr(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_Programs_General_X_MlpNet(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
