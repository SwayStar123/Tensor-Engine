// Lean compiler output
// Module: TensorEngine.Proofs.AttentionLimit.Gram2
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.AttentionLimit.Chain public import TensorEngine.Proofs.AttentionLimit.Pos public import TensorEngine.Proofs.AttentionLimit.Recon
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
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_str___override(lean_object*, lean_object*);
lean_object* l_Lean_Name_num___override(lean_object*, lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr2(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node4(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesNull(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesIdent(lean_object*, lean_object*);
uint8_t l_Lean_Syntax_matchesLit(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_replaceRef(lean_object*, lean_object*);
lean_object* l_Array_mkArray0(lean_object*);
lean_object* lean_mk_empty_array_with_capacity(lean_object*);
lean_object* lean_array_push(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Name_mkStr3(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "_private"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 214, 75, 80, 34, 198, 193, 153)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__1_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(60, 86, 75, 104, 125, 210, 160, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__3_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Proofs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__3_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__4_value),LEAN_SCALAR_PTR_LITERAL(83, 3, 10, 103, 110, 218, 85, 76)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "AttentionLimit"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__5_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__6_value),LEAN_SCALAR_PTR_LITERAL(14, 172, 54, 56, 197, 211, 154, 68)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "Gram2"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__7_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__8_value),LEAN_SCALAR_PTR_LITERAL(75, 251, 235, 241, 113, 130, 201, 144)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(54, 9, 55, 64, 116, 159, 113, 145)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__10_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(225, 66, 198, 151, 57, 50, 224, 230)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "Programs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__11_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(90, 30, 235, 253, 185, 59, 88, 148)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__13_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "AttnNet"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__13_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(156, 232, 170, 212, 100, 6, 152, 113)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__15_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "Gm2"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__15_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__16_value),LEAN_SCALAR_PTR_LITERAL(195, 109, 88, 225, 181, 166, 122, 7)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termNN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__18_value),LEAN_SCALAR_PTR_LITERAL(90, 251, 107, 218, 137, 78, 94, 27)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__19_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "NN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__20_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__19_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__21_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__22_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__22_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Term"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "app"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(69, 118, 10, 41, 220, 156, 243, 179)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "numbering"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__5_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(128, 59, 92, 5, 153, 215, 181, 159)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__5_value),LEAN_SCALAR_PTR_LITERAL(254, 227, 127, 183, 100, 97, 146, 100)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__9_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__10_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__11_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "S"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__13_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(62, 195, 36, 120, 91, 230, 214, 91)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__13_value),LEAN_SCALAR_PTR_LITERAL(62, 195, 36, 120, 91, 230, 214, 91)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "_@"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__16_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(95, 65, 61, 87, 86, 32, 103, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(132, 188, 232, 204, 204, 228, 130, 18)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__19_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__4_value),LEAN_SCALAR_PTR_LITERAL(107, 116, 54, 129, 231, 114, 218, 26)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__20_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__6_value),LEAN_SCALAR_PTR_LITERAL(6, 109, 0, 84, 101, 41, 53, 19)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__21_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__8_value),LEAN_SCALAR_PTR_LITERAL(163, 89, 29, 128, 81, 231, 252, 184)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__22_value),((lean_object*)(((size_t)(52060014) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(20, 44, 148, 208, 147, 219, 245, 165)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__23_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "_hygCtx"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__24_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__23_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(219, 22, 143, 118, 152, 220, 154, 120)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__25_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "_hyg"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__25_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(59, 93, 206, 52, 246, 91, 85, 61)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__27_value),((lean_object*)(((size_t)(27) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(74, 128, 82, 78, 164, 35, 90, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__28_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__29_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__30_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "d"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__31_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__31_value),LEAN_SCALAR_PTR_LITERAL(48, 234, 148, 175, 115, 149, 2, 231)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__31_value),LEAN_SCALAR_PTR_LITERAL(48, 234, 148, 175, 115, 149, 2, 231)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__34_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(49, 238, 111, 35, 254, 128, 123, 68)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__35_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(34, 79, 176, 213, 255, 154, 160, 132)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__36_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__4_value),LEAN_SCALAR_PTR_LITERAL(205, 130, 150, 22, 160, 182, 109, 181)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__37_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__6_value),LEAN_SCALAR_PTR_LITERAL(104, 197, 136, 242, 79, 240, 236, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__38_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__38_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__8_value),LEAN_SCALAR_PTR_LITERAL(45, 114, 12, 124, 182, 116, 244, 199)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__39_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__39_value),((lean_object*)(((size_t)(52060014) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(18, 254, 6, 79, 30, 146, 222, 231)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__40 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__40_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__40_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(93, 3, 41, 232, 43, 240, 6, 0)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__41 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__41_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(61, 224, 38, 105, 4, 53, 195, 172)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__42_value),((lean_object*)(((size_t)(28) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(96, 167, 80, 73, 172, 151, 108, 186)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__43_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__43_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__44 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__44_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__44_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__45 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__45_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "num"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__46_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(227, 68, 22, 222, 47, 51, 204, 84)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "2"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termSP"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__0_value),LEAN_SCALAR_PTR_LITERAL(135, 61, 115, 12, 26, 47, 124, 180)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "SP"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "attnSpec"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(148, 125, 147, 86, 7, 223, 153, 166)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(106, 43, 186, 202, 26, 238, 185, 33)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__5_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "namedArgument"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(226, 89, 129, 113, 173, 121, 169, 188)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "T"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__9_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__9_value),LEAN_SCALAR_PTR_LITERAL(135, 253, 241, 228, 175, 24, 236, 176)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = ":="};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__12_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "x"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__14_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__14_value),LEAN_SCALAR_PTR_LITERAL(243, 101, 181, 186, 114, 114, 131, 189)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__14_value),LEAN_SCALAR_PTR_LITERAL(243, 101, 181, 186, 114, 114, 131, 189)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__17_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(134, 196, 81, 118, 232, 200, 63, 97)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__18_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__18_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 253, 120, 42, 239, 124, 254, 2)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__19_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__4_value),LEAN_SCALAR_PTR_LITERAL(146, 67, 162, 45, 81, 89, 167, 39)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__20_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__6_value),LEAN_SCALAR_PTR_LITERAL(227, 186, 165, 31, 87, 166, 79, 235)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__21_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__8_value),LEAN_SCALAR_PTR_LITERAL(154, 228, 235, 245, 41, 16, 238, 173)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__22_value),((lean_object*)(((size_t)(52060014) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(65, 87, 248, 231, 9, 1, 121, 57)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__23_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__23_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(130, 72, 164, 228, 48, 130, 197, 250)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__24_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__24_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(142, 63, 200, 156, 241, 213, 93, 39)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__25_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__25_value),((lean_object*)(((size_t)(29) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(131, 67, 169, 166, 1, 77, 42, 255)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__26 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__26_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__26_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__27_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__28_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "η"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__29_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__29_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__29_value),LEAN_SCALAR_PTR_LITERAL(221, 147, 74, 223, 50, 88, 254, 190)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__32_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__32_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(192, 17, 190, 173, 88, 190, 17, 35)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__33 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__33_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__33_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(199, 64, 135, 92, 12, 140, 110, 247)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__34_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__4_value),LEAN_SCALAR_PTR_LITERAL(108, 150, 5, 87, 17, 16, 170, 67)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__35_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__6_value),LEAN_SCALAR_PTR_LITERAL(29, 19, 133, 249, 227, 240, 197, 47)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__36_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__8_value),LEAN_SCALAR_PTR_LITERAL(60, 182, 218, 30, 127, 115, 32, 254)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__37_value),((lean_object*)(((size_t)(52060014) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(247, 108, 40, 162, 129, 238, 134, 147)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__38_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__38_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(60, 130, 56, 248, 152, 157, 7, 8)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__39_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__40_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__39_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(136, 163, 16, 44, 213, 112, 125, 236)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__40 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__40_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__40_value),((lean_object*)(((size_t)(30) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(172, 37, 71, 31, 31, 127, 147, 131)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__41 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__41_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__42_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__43_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__44 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__44_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__44_value),LEAN_SCALAR_PTR_LITERAL(124, 9, 161, 194, 227, 100, 20, 110)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "hygienicLParen"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__46_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__46_value),LEAN_SCALAR_PTR_LITERAL(41, 104, 206, 51, 21, 254, 100, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "hygieneInfo"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__48_value),LEAN_SCALAR_PTR_LITERAL(27, 64, 36, 144, 170, 151, 255, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 1, .m_capacity = 1, .m_length = 0, .m_data = ""};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__50_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__16_value),LEAN_SCALAR_PTR_LITERAL(142, 178, 173, 31, 52, 104, 57, 198)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__52_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__53_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__54_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Gm"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__54 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__54_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__54_value),LEAN_SCALAR_PTR_LITERAL(118, 228, 96, 48, 64, 175, 6, 72)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__55_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__56 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__56_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "Heads"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__57 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__57_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Fz"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__58 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__58_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__57_value),LEAN_SCALAR_PTR_LITERAL(153, 162, 20, 184, 157, 63, 82, 7)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__58_value),LEAN_SCALAR_PTR_LITERAL(237, 216, 60, 24, 200, 233, 146, 48)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__59_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__60 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__60_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__61_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Finset"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__61 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__61_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__61_value),LEAN_SCALAR_PTR_LITERAL(87, 75, 221, 45, 221, 79, 84, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__62 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__62_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__62_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__63_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__63_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__64 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__64_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__60_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__64_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__65 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__65_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__56_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__65_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__66 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__66_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__53_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__66_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__67 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__67_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__68_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Ch.dlY"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__68 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__68_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "Ch"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__70 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__70_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "dlY"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__71 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__71_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__70_value),LEAN_SCALAR_PTR_LITERAL(170, 184, 253, 212, 225, 145, 161, 74)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__71_value),LEAN_SCALAR_PTR_LITERAL(90, 200, 7, 11, 198, 134, 118, 194)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__70_value),LEAN_SCALAR_PTR_LITERAL(212, 186, 217, 19, 175, 72, 124, 150)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__71_value),LEAN_SCALAR_PTR_LITERAL(252, 224, 131, 82, 142, 195, 197, 247)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__74 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__74_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__75_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__74_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__75 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__75_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "y"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__76 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__76_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__76_value),LEAN_SCALAR_PTR_LITERAL(72, 55, 55, 9, 143, 73, 230, 150)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__76_value),LEAN_SCALAR_PTR_LITERAL(72, 55, 55, 9, 143, 73, 230, 150)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__79 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__79_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__79_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(121, 228, 88, 0, 134, 101, 166, 204)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__80 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__80_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__80_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(186, 149, 74, 180, 128, 197, 233, 119)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__81 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__81_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__82_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__81_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__4_value),LEAN_SCALAR_PTR_LITERAL(85, 85, 134, 182, 62, 127, 197, 212)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__82 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__82_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__82_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__6_value),LEAN_SCALAR_PTR_LITERAL(144, 24, 128, 104, 239, 121, 20, 86)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__83 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__83_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__83_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__8_value),LEAN_SCALAR_PTR_LITERAL(85, 138, 22, 158, 234, 83, 49, 117)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__84 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__84_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__85_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__84_value),((lean_object*)(((size_t)(52060014) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(26, 80, 130, 236, 192, 238, 83, 154)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__85 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__85_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__85_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(181, 252, 155, 29, 173, 192, 15, 20)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__86 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__86_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__86_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__26_value),LEAN_SCALAR_PTR_LITERAL(245, 12, 78, 140, 240, 20, 38, 10)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__87 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__87_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__87_value),((lean_object*)(((size_t)(31) << 1) | 1)),LEAN_SCALAR_PTR_LITERAL(231, 86, 247, 135, 245, 52, 158, 146)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__88 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__88_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__89_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__88_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__89 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__89_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__90_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__89_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__90 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__90_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__attnSpec__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__attnSpec__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termZZ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__0_value),LEAN_SCALAR_PTR_LITERAL(184, 217, 193, 178, 65, 237, 0, 119)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ZZ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "RE.ZF"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__1;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "RE"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ZF"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(47, 169, 175, 62, 147, 31, 58, 243)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(105, 20, 109, 244, 168, 234, 3, 224)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__5_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__7_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__RE__ZF__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__RE__ZF__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termEV"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__0_value),LEAN_SCALAR_PTR_LITERAL(153, 237, 228, 118, 237, 165, 112, 48)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "EV"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "ev"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(215, 15, 53, 150, 187, 239, 33, 102)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__54_value),LEAN_SCALAR_PTR_LITERAL(118, 228, 96, 48, 64, 175, 6, 72)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(174, 100, 252, 58, 9, 169, 111, 191)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__ev__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__ev__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 5, .m_data = "termγ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__0_value),LEAN_SCALAR_PTR_LITERAL(225, 80, 145, 175, 223, 94, 60, 72)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 1, .m_data = "γ"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "gauss"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(223, 232, 19, 67, 88, 86, 145, 105)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__54_value),LEAN_SCALAR_PTR_LITERAL(118, 228, 96, 48, 64, 175, 6, 72)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(6, 131, 83, 93, 108, 159, 17, 224)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__gauss__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__gauss__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termGamN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__0_value),LEAN_SCALAR_PTR_LITERAL(193, 206, 206, 121, 88, 229, 117, 231)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "GamN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "GamA"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(222, 146, 160, 77, 30, 160, 195, 56)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__54_value),LEAN_SCALAR_PTR_LITERAL(118, 228, 96, 48, 64, 175, 6, 72)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(7, 41, 58, 1, 105, 4, 104, 52)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__GamA__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__GamA__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "termMS"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__0_value),LEAN_SCALAR_PTR_LITERAL(94, 33, 166, 43, 89, 67, 82, 151)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 3, .m_capacity = 3, .m_length = 2, .m_data = "MS"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "mstar"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__0_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__1_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__1;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(165, 204, 122, 219, 145, 81, 64, 102)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__57_value),LEAN_SCALAR_PTR_LITERAL(153, 162, 20, 184, 157, 63, 82, 7)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__58_value),LEAN_SCALAR_PTR_LITERAL(237, 216, 60, 24, 200, 233, 146, 48)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(147, 137, 119, 85, 153, 48, 184, 46)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__4_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__5_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__Heads__Fz__mstar__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__Heads__Fz__mstar__1___boxed(lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "termInpN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__0_value),LEAN_SCALAR_PTR_LITERAL(42, 14, 180, 26, 126, 196, 101, 151)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "inpN"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 5}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "proj"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(75, 170, 162, 138, 136, 204, 251, 229)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(103, 149, 207, 196, 17, 4, 77, 74)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__63_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__60_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__2_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__56_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__4_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__53_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__4_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__5 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__5_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__3_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__6_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__6_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__7_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__26_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__8_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__9_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__41_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__10_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__10_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__11 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__11_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__73_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__12_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__88_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__14_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__15_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "."};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 4, .m_capacity = 4, .m_length = 3, .m_data = "inp"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__17_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__18_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__18;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(157, 174, 57, 168, 26, 61, 187, 5)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__19 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__19_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__20_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__20_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__20_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__20_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__17_value),LEAN_SCALAR_PTR_LITERAL(177, 127, 26, 129, 110, 84, 60, 52)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__20_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__21_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__22_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_attnInp_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_attnInp_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_attnInp_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 12, .m_capacity = 12, .m_length = 11, .m_data = "tacticBsimp"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__0_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__17_value),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__0_value),LEAN_SCALAR_PTR_LITERAL(85, 83, 229, 238, 205, 209, 99, 250)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__1_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "bsimp"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__2_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 8, .m_other = 1, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__2_value),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__1_value),((lean_object*)(((size_t)(1024) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__3_value)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__4_value;
LEAN_EXPORT const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__4_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Tactic"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__0 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__0_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "simp"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__1 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__1_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(50, 13, 241, 145, 67, 153, 105, 177)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "optConfig"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__3 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__3_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(137, 208, 10, 74, 108, 50, 106, 48)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__5;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "only"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__6 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__6_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "["};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__7 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__7_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "simpLemma"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__8 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__8_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(38, 215, 101, 250, 181, 108, 118, 102)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "RE.bil_add_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__10 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__10_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__11_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__11;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "bil_add_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__12 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__12_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__13_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__13_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__12_value),LEAN_SCALAR_PTR_LITERAL(119, 149, 205, 37, 83, 212, 233, 85)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__13 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__13_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__12_value),LEAN_SCALAR_PTR_LITERAL(241, 181, 242, 171, 132, 184, 80, 131)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__14_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__15 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__15_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__15_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__16 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__16_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ","};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__17 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__17_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_add_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__18 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__18_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__19_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__19;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_add_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__20 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__20_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__21_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__21_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__20_value),LEAN_SCALAR_PTR_LITERAL(95, 41, 7, 190, 154, 127, 53, 215)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__21 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__21_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__20_value),LEAN_SCALAR_PTR_LITERAL(57, 255, 64, 151, 18, 199, 13, 202)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__23_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__22_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__23 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__23_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__23_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__24 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__24_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "RE.bil_sub_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__25 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__25_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__26_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__26;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "bil_sub_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__27 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__27_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__28_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__28_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(138, 224, 44, 14, 136, 108, 134, 101)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__28 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__28_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__27_value),LEAN_SCALAR_PTR_LITERAL(100, 126, 241, 197, 213, 216, 195, 88)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__30_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__29_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__30 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__30_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__30_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__31 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__31_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_sub_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__32 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__32_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__33_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__33;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_sub_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__34 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__34_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__35_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__35_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__34_value),LEAN_SCALAR_PTR_LITERAL(199, 35, 219, 113, 210, 137, 161, 148)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__35 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__35_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__34_value),LEAN_SCALAR_PTR_LITERAL(161, 169, 27, 7, 151, 180, 12, 174)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__36_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__37 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__37_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__37_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__38 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__38_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_smul_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__39 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__39_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__40_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__40;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__41_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_smul_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__41 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__41_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__42_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__42_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__42_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__41_value),LEAN_SCALAR_PTR_LITERAL(56, 55, 151, 1, 46, 36, 225, 57)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__42 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__42_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__41_value),LEAN_SCALAR_PTR_LITERAL(6, 174, 202, 54, 84, 74, 46, 74)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__44_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__43_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__44 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__44_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__45_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__44_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__45 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__45_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__46_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "RE.bil_smul_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__46 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__46_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__47_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__47;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__48_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "bil_smul_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__48 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__48_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__49_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__49_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__49_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__48_value),LEAN_SCALAR_PTR_LITERAL(217, 41, 137, 173, 97, 86, 127, 170)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__49 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__49_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__48_value),LEAN_SCALAR_PTR_LITERAL(191, 126, 135, 255, 97, 176, 29, 169)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__51_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__50_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__51 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__51_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__52_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__51_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__52 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__52_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__53_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "RE.bil_sum_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__53 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__53_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__54_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__54;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__55_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "bil_sum_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__55 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__55_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__56_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__56_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__56_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__55_value),LEAN_SCALAR_PTR_LITERAL(159, 238, 54, 116, 48, 227, 11, 42)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__56 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__56_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__55_value),LEAN_SCALAR_PTR_LITERAL(121, 132, 107, 229, 49, 13, 150, 253)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__58_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__57_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__58 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__58_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__59_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__58_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__59 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__59_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__60_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_sum_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__60 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__60_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__61_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__61;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__62_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_sum_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__62 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__62_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__63_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__63_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__63_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__62_value),LEAN_SCALAR_PTR_LITERAL(86, 86, 77, 61, 68, 204, 66, 61)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__63 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__63_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__62_value),LEAN_SCALAR_PTR_LITERAL(232, 108, 43, 24, 186, 152, 25, 136)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__65_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__64_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__65 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__65_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__66_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__65_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__66 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__66_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__67_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 17, .m_capacity = 17, .m_length = 16, .m_data = "RE.bil_zero_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__67 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__67_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__68_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__68;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__69_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "bil_zero_left"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__69 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__69_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__70_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__70_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__70_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__69_value),LEAN_SCALAR_PTR_LITERAL(147, 225, 92, 102, 5, 231, 235, 22)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__70 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__70_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__69_value),LEAN_SCALAR_PTR_LITERAL(5, 232, 123, 165, 217, 68, 167, 211)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__72_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__71_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__72 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__72_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__73_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__72_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__73 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__73_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__74_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "RE.bil_zero_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__74 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__74_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__75_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__75;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__76_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 15, .m_capacity = 15, .m_length = 14, .m_data = "bil_zero_right"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__76 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__76_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__77_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(177, 106, 226, 56, 127, 160, 220, 114)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__77_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__77_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__76_value),LEAN_SCALAR_PTR_LITERAL(149, 91, 50, 203, 221, 68, 158, 20)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__77 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__77_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(135, 70, 81, 181, 55, 73, 186, 192)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__76_value),LEAN_SCALAR_PTR_LITERAL(3, 173, 219, 181, 216, 95, 224, 187)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__79_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__78_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__79 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__79_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__80_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__79_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__80 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__80_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__81_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "Ch.B_bs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__81 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__81_value;
static lean_once_cell_t lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__82_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__82;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__83_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "B_bs"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__83 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__83_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__84_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__70_value),LEAN_SCALAR_PTR_LITERAL(170, 184, 253, 212, 225, 145, 161, 74)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__84_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__84_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__83_value),LEAN_SCALAR_PTR_LITERAL(3, 243, 177, 187, 199, 66, 86, 128)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__84 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__84_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__2_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value_aux_0),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__12_value),LEAN_SCALAR_PTR_LITERAL(255, 182, 129, 114, 73, 80, 30, 27)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value_aux_1),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__14_value),LEAN_SCALAR_PTR_LITERAL(189, 75, 30, 74, 74, 115, 141, 75)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value_aux_3 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value_aux_2),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__70_value),LEAN_SCALAR_PTR_LITERAL(212, 186, 217, 19, 175, 72, 124, 150)}};
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value_aux_3),((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__83_value),LEAN_SCALAR_PTR_LITERAL(125, 137, 83, 166, 215, 8, 3, 195)}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__86_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__85_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__86 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__86_value;
static const lean_ctor_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__87_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__86_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__87 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__87_value;
static const lean_string_object lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__88_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "]"};
static const lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__88 = (const lean_object*)&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__88_value;
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___boxed(lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6(void){
_start:
{
lean_object* v___x_61_; lean_object* v___x_62_; 
v___x_61_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__5));
v___x_62_ = l_String_toRawSubstring_x27(v___x_61_);
return v___x_62_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14(void){
_start:
{
lean_object* v___x_80_; lean_object* v___x_81_; 
v___x_80_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__13));
v___x_81_ = l_String_toRawSubstring_x27(v___x_80_);
return v___x_81_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32(void){
_start:
{
lean_object* v___x_124_; lean_object* v___x_125_; 
v___x_124_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__31));
v___x_125_ = l_String_toRawSubstring_x27(v___x_124_);
return v___x_125_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1(lean_object* v_x_168_, lean_object* v_a_169_, lean_object* v_a_170_){
_start:
{
lean_object* v___x_171_; uint8_t v___x_172_; 
v___x_171_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__19));
v___x_172_ = l_Lean_Syntax_isOfKind(v_x_168_, v___x_171_);
if (v___x_172_ == 0)
{
lean_object* v___x_173_; lean_object* v___x_174_; 
v___x_173_ = lean_box(1);
v___x_174_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_174_, 0, v___x_173_);
lean_ctor_set(v___x_174_, 1, v_a_170_);
return v___x_174_;
}
else
{
lean_object* v_quotContext_175_; lean_object* v_currMacroScope_176_; lean_object* v_ref_177_; uint8_t v___x_178_; lean_object* v___x_179_; lean_object* v___x_180_; lean_object* v___x_181_; lean_object* v___x_182_; lean_object* v___x_183_; lean_object* v___x_184_; lean_object* v___x_185_; lean_object* v___x_186_; lean_object* v___x_187_; lean_object* v___x_188_; lean_object* v___x_189_; lean_object* v___x_190_; lean_object* v___x_191_; lean_object* v___x_192_; lean_object* v___x_193_; lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; lean_object* v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; lean_object* v___x_201_; lean_object* v___x_202_; lean_object* v___x_203_; 
v_quotContext_175_ = lean_ctor_get(v_a_169_, 1);
v_currMacroScope_176_ = lean_ctor_get(v_a_169_, 2);
v_ref_177_ = lean_ctor_get(v_a_169_, 5);
v___x_178_ = 0;
v___x_179_ = l_Lean_SourceInfo_fromRef(v_ref_177_, v___x_178_);
v___x_180_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
v___x_181_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6);
v___x_182_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
lean_inc_n(v_currMacroScope_176_, 3);
lean_inc_n(v_quotContext_175_, 3);
v___x_183_ = l_Lean_addMacroScope(v_quotContext_175_, v___x_182_, v_currMacroScope_176_);
v___x_184_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__10));
lean_inc_n(v___x_179_, 6);
v___x_185_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_185_, 0, v___x_179_);
lean_ctor_set(v___x_185_, 1, v___x_181_);
lean_ctor_set(v___x_185_, 2, v___x_183_);
lean_ctor_set(v___x_185_, 3, v___x_184_);
v___x_186_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12));
v___x_187_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14);
v___x_188_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_189_ = l_Lean_addMacroScope(v_quotContext_175_, v___x_188_, v_currMacroScope_176_);
v___x_190_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__30));
v___x_191_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_191_, 0, v___x_179_);
lean_ctor_set(v___x_191_, 1, v___x_187_);
lean_ctor_set(v___x_191_, 2, v___x_189_);
lean_ctor_set(v___x_191_, 3, v___x_190_);
v___x_192_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32);
v___x_193_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_194_ = l_Lean_addMacroScope(v_quotContext_175_, v___x_193_, v_currMacroScope_176_);
v___x_195_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__45));
v___x_196_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_196_, 0, v___x_179_);
lean_ctor_set(v___x_196_, 1, v___x_192_);
lean_ctor_set(v___x_196_, 2, v___x_194_);
lean_ctor_set(v___x_196_, 3, v___x_195_);
v___x_197_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_198_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_199_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_199_, 0, v___x_179_);
lean_ctor_set(v___x_199_, 1, v___x_198_);
v___x_200_ = l_Lean_Syntax_node1(v___x_179_, v___x_197_, v___x_199_);
v___x_201_ = l_Lean_Syntax_node3(v___x_179_, v___x_186_, v___x_191_, v___x_196_, v___x_200_);
v___x_202_ = l_Lean_Syntax_node2(v___x_179_, v___x_180_, v___x_185_, v___x_201_);
v___x_203_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_203_, 0, v___x_202_);
lean_ctor_set(v___x_203_, 1, v_a_170_);
return v___x_203_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___boxed(lean_object* v_x_204_, lean_object* v_a_205_, lean_object* v_a_206_){
_start:
{
lean_object* v_res_207_; 
v_res_207_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1(v_x_204_, v_a_205_, v_a_206_);
lean_dec_ref(v_a_205_);
return v_res_207_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1(lean_object* v_x_211_, lean_object* v_a_212_, lean_object* v_a_213_){
_start:
{
lean_object* v___x_214_; uint8_t v___x_215_; 
v___x_214_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
lean_inc(v_x_211_);
v___x_215_ = l_Lean_Syntax_isOfKind(v_x_211_, v___x_214_);
if (v___x_215_ == 0)
{
lean_object* v___x_216_; lean_object* v___x_217_; 
lean_dec(v_x_211_);
v___x_216_ = lean_box(0);
v___x_217_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_217_, 0, v___x_216_);
lean_ctor_set(v___x_217_, 1, v_a_213_);
return v___x_217_;
}
else
{
lean_object* v___x_218_; lean_object* v___x_219_; lean_object* v___x_220_; uint8_t v___x_221_; 
v___x_218_ = lean_unsigned_to_nat(0u);
v___x_219_ = l_Lean_Syntax_getArg(v_x_211_, v___x_218_);
v___x_220_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1));
lean_inc(v___x_219_);
v___x_221_ = l_Lean_Syntax_isOfKind(v___x_219_, v___x_220_);
if (v___x_221_ == 0)
{
lean_object* v___x_222_; lean_object* v___x_223_; 
lean_dec(v___x_219_);
lean_dec(v_x_211_);
v___x_222_ = lean_box(0);
v___x_223_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_223_, 0, v___x_222_);
lean_ctor_set(v___x_223_, 1, v_a_213_);
return v___x_223_;
}
else
{
lean_object* v___x_224_; lean_object* v___x_225_; lean_object* v___x_226_; uint8_t v___x_227_; 
v___x_224_ = lean_unsigned_to_nat(1u);
v___x_225_ = l_Lean_Syntax_getArg(v_x_211_, v___x_224_);
lean_dec(v_x_211_);
v___x_226_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_225_);
v___x_227_ = l_Lean_Syntax_matchesNull(v___x_225_, v___x_226_);
if (v___x_227_ == 0)
{
lean_object* v___x_228_; lean_object* v___x_229_; 
lean_dec(v___x_225_);
lean_dec(v___x_219_);
v___x_228_ = lean_box(0);
v___x_229_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_229_, 0, v___x_228_);
lean_ctor_set(v___x_229_, 1, v_a_213_);
return v___x_229_;
}
else
{
lean_object* v___x_230_; lean_object* v___x_231_; uint8_t v___x_232_; 
v___x_230_ = l_Lean_Syntax_getArg(v___x_225_, v___x_218_);
v___x_231_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_232_ = l_Lean_Syntax_matchesIdent(v___x_230_, v___x_231_);
lean_dec(v___x_230_);
if (v___x_232_ == 0)
{
lean_object* v___x_233_; lean_object* v___x_234_; 
lean_dec(v___x_225_);
lean_dec(v___x_219_);
v___x_233_ = lean_box(0);
v___x_234_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_234_, 0, v___x_233_);
lean_ctor_set(v___x_234_, 1, v_a_213_);
return v___x_234_;
}
else
{
lean_object* v___x_235_; lean_object* v___x_236_; uint8_t v___x_237_; 
v___x_235_ = l_Lean_Syntax_getArg(v___x_225_, v___x_224_);
v___x_236_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_237_ = l_Lean_Syntax_matchesIdent(v___x_235_, v___x_236_);
lean_dec(v___x_235_);
if (v___x_237_ == 0)
{
lean_object* v___x_238_; lean_object* v___x_239_; 
lean_dec(v___x_225_);
lean_dec(v___x_219_);
v___x_238_ = lean_box(0);
v___x_239_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_239_, 0, v___x_238_);
lean_ctor_set(v___x_239_, 1, v_a_213_);
return v___x_239_;
}
else
{
lean_object* v___x_240_; lean_object* v___x_241_; lean_object* v___x_242_; lean_object* v___x_243_; uint8_t v___x_244_; 
v___x_240_ = lean_unsigned_to_nat(2u);
v___x_241_ = l_Lean_Syntax_getArg(v___x_225_, v___x_240_);
lean_dec(v___x_225_);
v___x_242_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_243_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_244_ = l_Lean_Syntax_matchesLit(v___x_241_, v___x_242_, v___x_243_);
lean_dec(v___x_241_);
if (v___x_244_ == 0)
{
lean_object* v___x_245_; lean_object* v___x_246_; 
lean_dec(v___x_219_);
v___x_245_ = lean_box(0);
v___x_246_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_246_, 0, v___x_245_);
lean_ctor_set(v___x_246_, 1, v_a_213_);
return v___x_246_;
}
else
{
lean_object* v_ref_247_; uint8_t v___x_248_; lean_object* v___x_249_; lean_object* v___x_250_; lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_254_; 
v_ref_247_ = l_Lean_replaceRef(v___x_219_, v_a_212_);
lean_dec(v___x_219_);
v___x_248_ = 0;
v___x_249_ = l_Lean_SourceInfo_fromRef(v_ref_247_, v___x_248_);
lean_dec(v_ref_247_);
v___x_250_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__19));
v___x_251_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termNN___closed__20));
lean_inc(v___x_249_);
v___x_252_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_252_, 0, v___x_249_);
lean_ctor_set(v___x_252_, 1, v___x_251_);
v___x_253_ = l_Lean_Syntax_node1(v___x_249_, v___x_250_, v___x_252_);
v___x_254_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_254_, 0, v___x_253_);
lean_ctor_set(v___x_254_, 1, v_a_213_);
return v___x_254_;
}
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___boxed(lean_object* v_x_255_, lean_object* v_a_256_, lean_object* v_a_257_){
_start:
{
lean_object* v_res_258_; 
v_res_258_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1(v_x_255_, v_a_256_, v_a_257_);
lean_dec(v_a_256_);
return v_res_258_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1(void){
_start:
{
lean_object* v___x_272_; lean_object* v___x_273_; 
v___x_272_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__0));
v___x_273_ = l_String_toRawSubstring_x27(v___x_272_);
return v___x_273_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10(void){
_start:
{
lean_object* v___x_295_; lean_object* v___x_296_; 
v___x_295_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__9));
v___x_296_ = l_String_toRawSubstring_x27(v___x_295_);
return v___x_296_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15(void){
_start:
{
lean_object* v___x_302_; lean_object* v___x_303_; 
v___x_302_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__14));
v___x_303_ = l_String_toRawSubstring_x27(v___x_302_);
return v___x_303_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30(void){
_start:
{
lean_object* v___x_343_; lean_object* v___x_344_; 
v___x_343_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__29));
v___x_344_ = l_String_toRawSubstring_x27(v___x_343_);
return v___x_344_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51(void){
_start:
{
lean_object* v___x_399_; lean_object* v___x_400_; 
v___x_399_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__50));
v___x_400_ = l_String_toRawSubstring_x27(v___x_399_);
return v___x_400_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69(void){
_start:
{
lean_object* v___x_443_; lean_object* v___x_444_; 
v___x_443_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__68));
v___x_444_ = l_String_toRawSubstring_x27(v___x_443_);
return v___x_444_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77(void){
_start:
{
lean_object* v___x_463_; lean_object* v___x_464_; 
v___x_463_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__76));
v___x_464_ = l_String_toRawSubstring_x27(v___x_463_);
return v___x_464_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1(lean_object* v_x_503_, lean_object* v_a_504_, lean_object* v_a_505_){
_start:
{
lean_object* v___x_506_; lean_object* v___x_507_; uint8_t v___x_508_; 
v___x_506_ = lean_box(0);
v___x_507_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__1));
v___x_508_ = l_Lean_Syntax_isOfKind(v_x_503_, v___x_507_);
if (v___x_508_ == 0)
{
lean_object* v___x_509_; lean_object* v___x_510_; 
v___x_509_ = lean_box(1);
v___x_510_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_510_, 0, v___x_509_);
lean_ctor_set(v___x_510_, 1, v_a_505_);
return v___x_510_;
}
else
{
lean_object* v_quotContext_511_; lean_object* v_currMacroScope_512_; lean_object* v_ref_513_; uint8_t v___x_514_; lean_object* v___x_515_; lean_object* v___x_516_; lean_object* v___x_517_; lean_object* v___x_518_; lean_object* v___x_519_; lean_object* v___x_520_; lean_object* v___x_521_; lean_object* v___x_522_; lean_object* v___x_523_; lean_object* v___x_524_; lean_object* v___x_525_; lean_object* v___x_526_; lean_object* v___x_527_; lean_object* v___x_528_; lean_object* v___x_529_; lean_object* v___x_530_; lean_object* v___x_531_; lean_object* v___x_532_; lean_object* v___x_533_; lean_object* v___x_534_; lean_object* v___x_535_; lean_object* v___x_536_; lean_object* v___x_537_; lean_object* v___x_538_; lean_object* v___x_539_; lean_object* v___x_540_; lean_object* v___x_541_; lean_object* v___x_542_; lean_object* v___x_543_; lean_object* v___x_544_; lean_object* v___x_545_; lean_object* v___x_546_; lean_object* v___x_547_; lean_object* v___x_548_; lean_object* v___x_549_; lean_object* v___x_550_; lean_object* v___x_551_; lean_object* v___x_552_; lean_object* v___x_553_; lean_object* v___x_554_; lean_object* v___x_555_; lean_object* v___x_556_; lean_object* v___x_557_; lean_object* v___x_558_; lean_object* v___x_559_; lean_object* v___x_560_; lean_object* v___x_561_; lean_object* v___x_562_; lean_object* v___x_563_; lean_object* v___x_564_; lean_object* v___x_565_; lean_object* v___x_566_; lean_object* v___x_567_; lean_object* v___x_568_; lean_object* v___x_569_; lean_object* v___x_570_; lean_object* v___x_571_; lean_object* v___x_572_; lean_object* v___x_573_; lean_object* v___x_574_; 
v_quotContext_511_ = lean_ctor_get(v_a_504_, 1);
v_currMacroScope_512_ = lean_ctor_get(v_a_504_, 2);
v_ref_513_ = lean_ctor_get(v_a_504_, 5);
v___x_514_ = 0;
v___x_515_ = l_Lean_SourceInfo_fromRef(v_ref_513_, v___x_514_);
v___x_516_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
v___x_517_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1);
v___x_518_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
lean_inc_n(v_currMacroScope_512_, 7);
lean_inc_n(v_quotContext_511_, 7);
v___x_519_ = l_Lean_addMacroScope(v_quotContext_511_, v___x_518_, v_currMacroScope_512_);
v___x_520_ = lean_box(0);
v___x_521_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__5));
lean_inc_n(v___x_515_, 19);
v___x_522_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_522_, 0, v___x_515_);
lean_ctor_set(v___x_522_, 1, v___x_517_);
lean_ctor_set(v___x_522_, 2, v___x_519_);
lean_ctor_set(v___x_522_, 3, v___x_521_);
v___x_523_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12));
v___x_524_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
v___x_525_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8));
v___x_526_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_526_, 0, v___x_515_);
lean_ctor_set(v___x_526_, 1, v___x_525_);
v___x_527_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10);
v___x_528_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_529_ = l_Lean_addMacroScope(v_quotContext_511_, v___x_528_, v_currMacroScope_512_);
v___x_530_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_530_, 0, v___x_515_);
lean_ctor_set(v___x_530_, 1, v___x_527_);
lean_ctor_set(v___x_530_, 2, v___x_529_);
lean_ctor_set(v___x_530_, 3, v___x_520_);
v___x_531_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__12));
v___x_532_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_532_, 0, v___x_515_);
lean_ctor_set(v___x_532_, 1, v___x_531_);
v___x_533_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_534_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_535_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_535_, 0, v___x_515_);
lean_ctor_set(v___x_535_, 1, v___x_534_);
v___x_536_ = l_Lean_Syntax_node1(v___x_515_, v___x_533_, v___x_535_);
v___x_537_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13));
v___x_538_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_538_, 0, v___x_515_);
lean_ctor_set(v___x_538_, 1, v___x_537_);
lean_inc_ref(v___x_538_);
lean_inc_ref(v___x_526_);
v___x_539_ = l_Lean_Syntax_node5(v___x_515_, v___x_524_, v___x_526_, v___x_530_, v___x_532_, v___x_536_, v___x_538_);
v___x_540_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15);
v___x_541_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_542_ = l_Lean_addMacroScope(v_quotContext_511_, v___x_541_, v_currMacroScope_512_);
v___x_543_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__28));
v___x_544_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_544_, 0, v___x_515_);
lean_ctor_set(v___x_544_, 1, v___x_540_);
lean_ctor_set(v___x_544_, 2, v___x_542_);
lean_ctor_set(v___x_544_, 3, v___x_543_);
v___x_545_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30);
v___x_546_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_547_ = l_Lean_addMacroScope(v_quotContext_511_, v___x_546_, v_currMacroScope_512_);
v___x_548_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__43));
v___x_549_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_549_, 0, v___x_515_);
lean_ctor_set(v___x_549_, 1, v___x_545_);
lean_ctor_set(v___x_549_, 2, v___x_547_);
lean_ctor_set(v___x_549_, 3, v___x_548_);
v___x_550_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45));
v___x_551_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47));
v___x_552_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49));
v___x_553_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51);
v___x_554_ = l_Lean_addMacroScope(v_quotContext_511_, v___x_506_, v_currMacroScope_512_);
v___x_555_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__67));
v___x_556_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_556_, 0, v___x_515_);
lean_ctor_set(v___x_556_, 1, v___x_553_);
lean_ctor_set(v___x_556_, 2, v___x_554_);
lean_ctor_set(v___x_556_, 3, v___x_555_);
v___x_557_ = l_Lean_Syntax_node1(v___x_515_, v___x_552_, v___x_556_);
v___x_558_ = l_Lean_Syntax_node2(v___x_515_, v___x_551_, v___x_526_, v___x_557_);
v___x_559_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69);
v___x_560_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_561_ = l_Lean_addMacroScope(v_quotContext_511_, v___x_560_, v_currMacroScope_512_);
v___x_562_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__75));
v___x_563_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_563_, 0, v___x_515_);
lean_ctor_set(v___x_563_, 1, v___x_559_);
lean_ctor_set(v___x_563_, 2, v___x_561_);
lean_ctor_set(v___x_563_, 3, v___x_562_);
v___x_564_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77);
v___x_565_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_566_ = l_Lean_addMacroScope(v_quotContext_511_, v___x_565_, v_currMacroScope_512_);
v___x_567_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__90));
v___x_568_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_568_, 0, v___x_515_);
lean_ctor_set(v___x_568_, 1, v___x_564_);
lean_ctor_set(v___x_568_, 2, v___x_566_);
lean_ctor_set(v___x_568_, 3, v___x_567_);
v___x_569_ = l_Lean_Syntax_node1(v___x_515_, v___x_523_, v___x_568_);
v___x_570_ = l_Lean_Syntax_node2(v___x_515_, v___x_516_, v___x_563_, v___x_569_);
v___x_571_ = l_Lean_Syntax_node3(v___x_515_, v___x_550_, v___x_558_, v___x_570_, v___x_538_);
v___x_572_ = l_Lean_Syntax_node4(v___x_515_, v___x_523_, v___x_539_, v___x_544_, v___x_549_, v___x_571_);
v___x_573_ = l_Lean_Syntax_node2(v___x_515_, v___x_516_, v___x_522_, v___x_572_);
v___x_574_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_574_, 0, v___x_573_);
lean_ctor_set(v___x_574_, 1, v_a_505_);
return v___x_574_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___boxed(lean_object* v_x_575_, lean_object* v_a_576_, lean_object* v_a_577_){
_start:
{
lean_object* v_res_578_; 
v_res_578_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1(v_x_575_, v_a_576_, v_a_577_);
lean_dec_ref(v_a_576_);
return v_res_578_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__attnSpec__1(lean_object* v_x_579_, lean_object* v_a_580_, lean_object* v_a_581_){
_start:
{
lean_object* v___x_582_; uint8_t v___x_583_; 
v___x_582_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
lean_inc(v_x_579_);
v___x_583_ = l_Lean_Syntax_isOfKind(v_x_579_, v___x_582_);
if (v___x_583_ == 0)
{
lean_object* v___x_584_; lean_object* v___x_585_; 
lean_dec(v_x_579_);
v___x_584_ = lean_box(0);
v___x_585_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_585_, 0, v___x_584_);
lean_ctor_set(v___x_585_, 1, v_a_581_);
return v___x_585_;
}
else
{
lean_object* v___x_586_; lean_object* v___x_587_; lean_object* v___x_588_; uint8_t v___x_589_; 
v___x_586_ = lean_unsigned_to_nat(0u);
v___x_587_ = l_Lean_Syntax_getArg(v_x_579_, v___x_586_);
v___x_588_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1));
lean_inc(v___x_587_);
v___x_589_ = l_Lean_Syntax_isOfKind(v___x_587_, v___x_588_);
if (v___x_589_ == 0)
{
lean_object* v___x_590_; lean_object* v___x_591_; 
lean_dec(v___x_587_);
lean_dec(v_x_579_);
v___x_590_ = lean_box(0);
v___x_591_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_591_, 0, v___x_590_);
lean_ctor_set(v___x_591_, 1, v_a_581_);
return v___x_591_;
}
else
{
lean_object* v___x_592_; lean_object* v___x_593_; lean_object* v___x_594_; uint8_t v___x_595_; 
v___x_592_ = lean_unsigned_to_nat(1u);
v___x_593_ = l_Lean_Syntax_getArg(v_x_579_, v___x_592_);
lean_dec(v_x_579_);
v___x_594_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_593_);
v___x_595_ = l_Lean_Syntax_matchesNull(v___x_593_, v___x_594_);
if (v___x_595_ == 0)
{
lean_object* v___x_596_; lean_object* v___x_597_; 
lean_dec(v___x_593_);
lean_dec(v___x_587_);
v___x_596_ = lean_box(0);
v___x_597_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_597_, 0, v___x_596_);
lean_ctor_set(v___x_597_, 1, v_a_581_);
return v___x_597_;
}
else
{
lean_object* v___x_598_; lean_object* v___x_599_; uint8_t v___x_600_; 
v___x_598_ = l_Lean_Syntax_getArg(v___x_593_, v___x_586_);
v___x_599_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
lean_inc(v___x_598_);
v___x_600_ = l_Lean_Syntax_isOfKind(v___x_598_, v___x_599_);
if (v___x_600_ == 0)
{
lean_object* v___x_601_; lean_object* v___x_602_; 
lean_dec(v___x_598_);
lean_dec(v___x_593_);
lean_dec(v___x_587_);
v___x_601_ = lean_box(0);
v___x_602_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_602_, 0, v___x_601_);
lean_ctor_set(v___x_602_, 1, v_a_581_);
return v___x_602_;
}
else
{
lean_object* v___x_603_; lean_object* v___x_604_; uint8_t v___x_605_; 
v___x_603_ = l_Lean_Syntax_getArg(v___x_598_, v___x_592_);
v___x_604_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_605_ = l_Lean_Syntax_matchesIdent(v___x_603_, v___x_604_);
lean_dec(v___x_603_);
if (v___x_605_ == 0)
{
lean_object* v___x_606_; lean_object* v___x_607_; 
lean_dec(v___x_598_);
lean_dec(v___x_593_);
lean_dec(v___x_587_);
v___x_606_ = lean_box(0);
v___x_607_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_607_, 0, v___x_606_);
lean_ctor_set(v___x_607_, 1, v_a_581_);
return v___x_607_;
}
else
{
lean_object* v___x_608_; lean_object* v___x_609_; lean_object* v___x_610_; lean_object* v___x_611_; uint8_t v___x_612_; 
v___x_608_ = lean_unsigned_to_nat(3u);
v___x_609_ = l_Lean_Syntax_getArg(v___x_598_, v___x_608_);
lean_dec(v___x_598_);
v___x_610_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_611_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_612_ = l_Lean_Syntax_matchesLit(v___x_609_, v___x_610_, v___x_611_);
lean_dec(v___x_609_);
if (v___x_612_ == 0)
{
lean_object* v___x_613_; lean_object* v___x_614_; 
lean_dec(v___x_593_);
lean_dec(v___x_587_);
v___x_613_ = lean_box(0);
v___x_614_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_614_, 0, v___x_613_);
lean_ctor_set(v___x_614_, 1, v_a_581_);
return v___x_614_;
}
else
{
lean_object* v___x_615_; lean_object* v___x_616_; uint8_t v___x_617_; 
v___x_615_ = l_Lean_Syntax_getArg(v___x_593_, v___x_592_);
v___x_616_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_617_ = l_Lean_Syntax_matchesIdent(v___x_615_, v___x_616_);
lean_dec(v___x_615_);
if (v___x_617_ == 0)
{
lean_object* v___x_618_; lean_object* v___x_619_; 
lean_dec(v___x_593_);
lean_dec(v___x_587_);
v___x_618_ = lean_box(0);
v___x_619_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_619_, 0, v___x_618_);
lean_ctor_set(v___x_619_, 1, v_a_581_);
return v___x_619_;
}
else
{
lean_object* v___x_620_; lean_object* v___x_621_; lean_object* v___x_622_; uint8_t v___x_623_; 
v___x_620_ = lean_unsigned_to_nat(2u);
v___x_621_ = l_Lean_Syntax_getArg(v___x_593_, v___x_620_);
v___x_622_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_623_ = l_Lean_Syntax_matchesIdent(v___x_621_, v___x_622_);
lean_dec(v___x_621_);
if (v___x_623_ == 0)
{
lean_object* v___x_624_; lean_object* v___x_625_; 
lean_dec(v___x_593_);
lean_dec(v___x_587_);
v___x_624_ = lean_box(0);
v___x_625_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_625_, 0, v___x_624_);
lean_ctor_set(v___x_625_, 1, v_a_581_);
return v___x_625_;
}
else
{
lean_object* v___x_626_; uint8_t v___x_627_; 
v___x_626_ = l_Lean_Syntax_getArg(v___x_593_, v___x_608_);
lean_dec(v___x_593_);
lean_inc(v___x_626_);
v___x_627_ = l_Lean_Syntax_isOfKind(v___x_626_, v___x_582_);
if (v___x_627_ == 0)
{
lean_object* v___x_628_; lean_object* v___x_629_; 
lean_dec(v___x_626_);
lean_dec(v___x_587_);
v___x_628_ = lean_box(0);
v___x_629_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_629_, 0, v___x_628_);
lean_ctor_set(v___x_629_, 1, v_a_581_);
return v___x_629_;
}
else
{
lean_object* v___x_630_; lean_object* v___x_631_; uint8_t v___x_632_; 
v___x_630_ = l_Lean_Syntax_getArg(v___x_626_, v___x_586_);
v___x_631_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_632_ = l_Lean_Syntax_matchesIdent(v___x_630_, v___x_631_);
lean_dec(v___x_630_);
if (v___x_632_ == 0)
{
lean_object* v___x_633_; lean_object* v___x_634_; 
lean_dec(v___x_626_);
lean_dec(v___x_587_);
v___x_633_ = lean_box(0);
v___x_634_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_634_, 0, v___x_633_);
lean_ctor_set(v___x_634_, 1, v_a_581_);
return v___x_634_;
}
else
{
lean_object* v___x_635_; uint8_t v___x_636_; 
v___x_635_ = l_Lean_Syntax_getArg(v___x_626_, v___x_592_);
lean_dec(v___x_626_);
lean_inc(v___x_635_);
v___x_636_ = l_Lean_Syntax_matchesNull(v___x_635_, v___x_592_);
if (v___x_636_ == 0)
{
lean_object* v___x_637_; lean_object* v___x_638_; 
lean_dec(v___x_635_);
lean_dec(v___x_587_);
v___x_637_ = lean_box(0);
v___x_638_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_638_, 0, v___x_637_);
lean_ctor_set(v___x_638_, 1, v_a_581_);
return v___x_638_;
}
else
{
lean_object* v___x_639_; lean_object* v___x_640_; uint8_t v___x_641_; 
v___x_639_ = l_Lean_Syntax_getArg(v___x_635_, v___x_586_);
lean_dec(v___x_635_);
v___x_640_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_641_ = l_Lean_Syntax_matchesIdent(v___x_639_, v___x_640_);
lean_dec(v___x_639_);
if (v___x_641_ == 0)
{
lean_object* v___x_642_; lean_object* v___x_643_; 
lean_dec(v___x_587_);
v___x_642_ = lean_box(0);
v___x_643_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_643_, 0, v___x_642_);
lean_ctor_set(v___x_643_, 1, v_a_581_);
return v___x_643_;
}
else
{
lean_object* v_ref_644_; uint8_t v___x_645_; lean_object* v___x_646_; lean_object* v___x_647_; lean_object* v___x_648_; lean_object* v___x_649_; lean_object* v___x_650_; lean_object* v___x_651_; 
v_ref_644_ = l_Lean_replaceRef(v___x_587_, v_a_580_);
lean_dec(v___x_587_);
v___x_645_ = 0;
v___x_646_ = l_Lean_SourceInfo_fromRef(v_ref_644_, v___x_645_);
lean_dec(v_ref_644_);
v___x_647_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__1));
v___x_648_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termSP___closed__2));
lean_inc(v___x_646_);
v___x_649_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_649_, 0, v___x_646_);
lean_ctor_set(v___x_649_, 1, v___x_648_);
v___x_650_ = l_Lean_Syntax_node1(v___x_646_, v___x_647_, v___x_649_);
v___x_651_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_651_, 0, v___x_650_);
lean_ctor_set(v___x_651_, 1, v_a_581_);
return v___x_651_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__attnSpec__1___boxed(lean_object* v_x_652_, lean_object* v_a_653_, lean_object* v_a_654_){
_start:
{
lean_object* v_res_655_; 
v_res_655_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__attnSpec__1(v_x_652_, v_a_653_, v_a_654_);
lean_dec(v_a_653_);
return v_res_655_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__1(void){
_start:
{
lean_object* v___x_669_; lean_object* v___x_670_; 
v___x_669_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__0));
v___x_670_ = l_String_toRawSubstring_x27(v___x_669_);
return v___x_670_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1(lean_object* v_x_688_, lean_object* v_a_689_, lean_object* v_a_690_){
_start:
{
lean_object* v___x_691_; lean_object* v___x_692_; uint8_t v___x_693_; 
v___x_691_ = lean_box(0);
v___x_692_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__1));
v___x_693_ = l_Lean_Syntax_isOfKind(v_x_688_, v___x_692_);
if (v___x_693_ == 0)
{
lean_object* v___x_694_; lean_object* v___x_695_; 
v___x_694_ = lean_box(1);
v___x_695_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_695_, 0, v___x_694_);
lean_ctor_set(v___x_695_, 1, v_a_690_);
return v___x_695_;
}
else
{
lean_object* v_quotContext_696_; lean_object* v_currMacroScope_697_; lean_object* v_ref_698_; uint8_t v___x_699_; lean_object* v___x_700_; lean_object* v___x_701_; lean_object* v___x_702_; lean_object* v___x_703_; lean_object* v___x_704_; lean_object* v___x_705_; lean_object* v___x_706_; lean_object* v___x_707_; lean_object* v___x_708_; lean_object* v___x_709_; lean_object* v___x_710_; lean_object* v___x_711_; lean_object* v___x_712_; lean_object* v___x_713_; lean_object* v___x_714_; lean_object* v___x_715_; lean_object* v___x_716_; lean_object* v___x_717_; lean_object* v___x_718_; lean_object* v___x_719_; lean_object* v___x_720_; lean_object* v___x_721_; lean_object* v___x_722_; lean_object* v___x_723_; lean_object* v___x_724_; lean_object* v___x_725_; lean_object* v___x_726_; lean_object* v___x_727_; lean_object* v___x_728_; lean_object* v___x_729_; lean_object* v___x_730_; lean_object* v___x_731_; lean_object* v___x_732_; lean_object* v___x_733_; lean_object* v___x_734_; lean_object* v___x_735_; lean_object* v___x_736_; lean_object* v___x_737_; lean_object* v___x_738_; lean_object* v___x_739_; lean_object* v___x_740_; lean_object* v___x_741_; lean_object* v___x_742_; lean_object* v___x_743_; lean_object* v___x_744_; lean_object* v___x_745_; lean_object* v___x_746_; lean_object* v___x_747_; lean_object* v___x_748_; lean_object* v___x_749_; lean_object* v___x_750_; lean_object* v___x_751_; lean_object* v___x_752_; lean_object* v___x_753_; lean_object* v___x_754_; lean_object* v___x_755_; lean_object* v___x_756_; lean_object* v___x_757_; lean_object* v___x_758_; lean_object* v___x_759_; lean_object* v___x_760_; lean_object* v___x_761_; lean_object* v___x_762_; lean_object* v___x_763_; lean_object* v___x_764_; lean_object* v___x_765_; lean_object* v___x_766_; lean_object* v___x_767_; lean_object* v___x_768_; lean_object* v___x_769_; lean_object* v___x_770_; lean_object* v___x_771_; lean_object* v___x_772_; lean_object* v___x_773_; lean_object* v___x_774_; lean_object* v___x_775_; lean_object* v___x_776_; lean_object* v___x_777_; lean_object* v___x_778_; lean_object* v___x_779_; lean_object* v___x_780_; lean_object* v___x_781_; lean_object* v___x_782_; lean_object* v___x_783_; lean_object* v___x_784_; lean_object* v___x_785_; 
v_quotContext_696_ = lean_ctor_get(v_a_689_, 1);
v_currMacroScope_697_ = lean_ctor_get(v_a_689_, 2);
v_ref_698_ = lean_ctor_get(v_a_689_, 5);
v___x_699_ = 0;
v___x_700_ = l_Lean_SourceInfo_fromRef(v_ref_698_, v___x_699_);
v___x_701_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
v___x_702_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__1);
v___x_703_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__4));
lean_inc_n(v_currMacroScope_697_, 11);
lean_inc_n(v_quotContext_696_, 11);
v___x_704_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_703_, v_currMacroScope_697_);
v___x_705_ = lean_box(0);
v___x_706_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___closed__7));
lean_inc_n(v___x_700_, 29);
v___x_707_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_707_, 0, v___x_700_);
lean_ctor_set(v___x_707_, 1, v___x_702_);
lean_ctor_set(v___x_707_, 2, v___x_704_);
lean_ctor_set(v___x_707_, 3, v___x_706_);
v___x_708_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12));
v___x_709_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45));
v___x_710_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47));
v___x_711_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8));
v___x_712_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_712_, 0, v___x_700_);
lean_ctor_set(v___x_712_, 1, v___x_711_);
v___x_713_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49));
v___x_714_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51);
v___x_715_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_691_, v_currMacroScope_697_);
v___x_716_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__67));
v___x_717_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_717_, 0, v___x_700_);
lean_ctor_set(v___x_717_, 1, v___x_714_);
lean_ctor_set(v___x_717_, 2, v___x_715_);
lean_ctor_set(v___x_717_, 3, v___x_716_);
v___x_718_ = l_Lean_Syntax_node1(v___x_700_, v___x_713_, v___x_717_);
lean_inc_ref(v___x_712_);
v___x_719_ = l_Lean_Syntax_node2(v___x_700_, v___x_710_, v___x_712_, v___x_718_);
v___x_720_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6);
v___x_721_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_722_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_721_, v_currMacroScope_697_);
v___x_723_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__10));
v___x_724_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_724_, 0, v___x_700_);
lean_ctor_set(v___x_724_, 1, v___x_720_);
lean_ctor_set(v___x_724_, 2, v___x_722_);
lean_ctor_set(v___x_724_, 3, v___x_723_);
v___x_725_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14);
v___x_726_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_727_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_726_, v_currMacroScope_697_);
v___x_728_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__30));
v___x_729_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_729_, 0, v___x_700_);
lean_ctor_set(v___x_729_, 1, v___x_725_);
lean_ctor_set(v___x_729_, 2, v___x_727_);
lean_ctor_set(v___x_729_, 3, v___x_728_);
v___x_730_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32);
v___x_731_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_732_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_731_, v_currMacroScope_697_);
v___x_733_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__45));
v___x_734_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_734_, 0, v___x_700_);
lean_ctor_set(v___x_734_, 1, v___x_730_);
lean_ctor_set(v___x_734_, 2, v___x_732_);
lean_ctor_set(v___x_734_, 3, v___x_733_);
v___x_735_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_736_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_737_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_737_, 0, v___x_700_);
lean_ctor_set(v___x_737_, 1, v___x_736_);
v___x_738_ = l_Lean_Syntax_node1(v___x_700_, v___x_735_, v___x_737_);
lean_inc(v___x_738_);
v___x_739_ = l_Lean_Syntax_node3(v___x_700_, v___x_708_, v___x_729_, v___x_734_, v___x_738_);
v___x_740_ = l_Lean_Syntax_node2(v___x_700_, v___x_701_, v___x_724_, v___x_739_);
v___x_741_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13));
v___x_742_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_742_, 0, v___x_700_);
lean_ctor_set(v___x_742_, 1, v___x_741_);
lean_inc_ref_n(v___x_742_, 3);
lean_inc_n(v___x_719_, 2);
v___x_743_ = l_Lean_Syntax_node3(v___x_700_, v___x_709_, v___x_719_, v___x_740_, v___x_742_);
v___x_744_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1);
v___x_745_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
v___x_746_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_745_, v_currMacroScope_697_);
v___x_747_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__5));
v___x_748_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_748_, 0, v___x_700_);
lean_ctor_set(v___x_748_, 1, v___x_744_);
lean_ctor_set(v___x_748_, 2, v___x_746_);
lean_ctor_set(v___x_748_, 3, v___x_747_);
v___x_749_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
v___x_750_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10);
v___x_751_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_752_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_751_, v_currMacroScope_697_);
v___x_753_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_753_, 0, v___x_700_);
lean_ctor_set(v___x_753_, 1, v___x_750_);
lean_ctor_set(v___x_753_, 2, v___x_752_);
lean_ctor_set(v___x_753_, 3, v___x_705_);
v___x_754_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__12));
v___x_755_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_755_, 0, v___x_700_);
lean_ctor_set(v___x_755_, 1, v___x_754_);
v___x_756_ = l_Lean_Syntax_node5(v___x_700_, v___x_749_, v___x_712_, v___x_753_, v___x_755_, v___x_738_, v___x_742_);
v___x_757_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15);
v___x_758_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_759_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_758_, v_currMacroScope_697_);
v___x_760_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__28));
v___x_761_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_761_, 0, v___x_700_);
lean_ctor_set(v___x_761_, 1, v___x_757_);
lean_ctor_set(v___x_761_, 2, v___x_759_);
lean_ctor_set(v___x_761_, 3, v___x_760_);
v___x_762_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30);
v___x_763_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_764_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_763_, v_currMacroScope_697_);
v___x_765_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__43));
v___x_766_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_766_, 0, v___x_700_);
lean_ctor_set(v___x_766_, 1, v___x_762_);
lean_ctor_set(v___x_766_, 2, v___x_764_);
lean_ctor_set(v___x_766_, 3, v___x_765_);
v___x_767_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69);
v___x_768_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_769_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_768_, v_currMacroScope_697_);
v___x_770_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__75));
v___x_771_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_771_, 0, v___x_700_);
lean_ctor_set(v___x_771_, 1, v___x_767_);
lean_ctor_set(v___x_771_, 2, v___x_769_);
lean_ctor_set(v___x_771_, 3, v___x_770_);
v___x_772_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77);
v___x_773_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_774_ = l_Lean_addMacroScope(v_quotContext_696_, v___x_773_, v_currMacroScope_697_);
v___x_775_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__90));
v___x_776_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_776_, 0, v___x_700_);
lean_ctor_set(v___x_776_, 1, v___x_772_);
lean_ctor_set(v___x_776_, 2, v___x_774_);
lean_ctor_set(v___x_776_, 3, v___x_775_);
v___x_777_ = l_Lean_Syntax_node1(v___x_700_, v___x_708_, v___x_776_);
v___x_778_ = l_Lean_Syntax_node2(v___x_700_, v___x_701_, v___x_771_, v___x_777_);
v___x_779_ = l_Lean_Syntax_node3(v___x_700_, v___x_709_, v___x_719_, v___x_778_, v___x_742_);
v___x_780_ = l_Lean_Syntax_node4(v___x_700_, v___x_708_, v___x_756_, v___x_761_, v___x_766_, v___x_779_);
v___x_781_ = l_Lean_Syntax_node2(v___x_700_, v___x_701_, v___x_748_, v___x_780_);
v___x_782_ = l_Lean_Syntax_node3(v___x_700_, v___x_709_, v___x_719_, v___x_781_, v___x_742_);
v___x_783_ = l_Lean_Syntax_node2(v___x_700_, v___x_708_, v___x_743_, v___x_782_);
v___x_784_ = l_Lean_Syntax_node2(v___x_700_, v___x_701_, v___x_707_, v___x_783_);
v___x_785_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_785_, 0, v___x_784_);
lean_ctor_set(v___x_785_, 1, v_a_690_);
return v___x_785_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1___boxed(lean_object* v_x_786_, lean_object* v_a_787_, lean_object* v_a_788_){
_start:
{
lean_object* v_res_789_; 
v_res_789_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termZZ__1(v_x_786_, v_a_787_, v_a_788_);
lean_dec_ref(v_a_787_);
return v_res_789_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__RE__ZF__1(lean_object* v_x_790_, lean_object* v_a_791_, lean_object* v_a_792_){
_start:
{
lean_object* v___x_793_; uint8_t v___x_794_; 
v___x_793_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
lean_inc(v_x_790_);
v___x_794_ = l_Lean_Syntax_isOfKind(v_x_790_, v___x_793_);
if (v___x_794_ == 0)
{
lean_object* v___x_795_; lean_object* v___x_796_; 
lean_dec(v_x_790_);
v___x_795_ = lean_box(0);
v___x_796_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_796_, 0, v___x_795_);
lean_ctor_set(v___x_796_, 1, v_a_792_);
return v___x_796_;
}
else
{
lean_object* v___x_797_; lean_object* v___x_798_; lean_object* v___x_799_; uint8_t v___x_800_; 
v___x_797_ = lean_unsigned_to_nat(0u);
v___x_798_ = l_Lean_Syntax_getArg(v_x_790_, v___x_797_);
v___x_799_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1));
lean_inc(v___x_798_);
v___x_800_ = l_Lean_Syntax_isOfKind(v___x_798_, v___x_799_);
if (v___x_800_ == 0)
{
lean_object* v___x_801_; lean_object* v___x_802_; 
lean_dec(v___x_798_);
lean_dec(v_x_790_);
v___x_801_ = lean_box(0);
v___x_802_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_802_, 0, v___x_801_);
lean_ctor_set(v___x_802_, 1, v_a_792_);
return v___x_802_;
}
else
{
lean_object* v___x_803_; lean_object* v___x_804_; lean_object* v___x_805_; uint8_t v___x_806_; 
v___x_803_ = lean_unsigned_to_nat(1u);
v___x_804_ = l_Lean_Syntax_getArg(v_x_790_, v___x_803_);
lean_dec(v_x_790_);
v___x_805_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_804_);
v___x_806_ = l_Lean_Syntax_matchesNull(v___x_804_, v___x_805_);
if (v___x_806_ == 0)
{
lean_object* v___x_807_; lean_object* v___x_808_; 
lean_dec(v___x_804_);
lean_dec(v___x_798_);
v___x_807_ = lean_box(0);
v___x_808_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_808_, 0, v___x_807_);
lean_ctor_set(v___x_808_, 1, v_a_792_);
return v___x_808_;
}
else
{
lean_object* v___x_809_; uint8_t v___x_810_; 
v___x_809_ = l_Lean_Syntax_getArg(v___x_804_, v___x_797_);
lean_inc(v___x_809_);
v___x_810_ = l_Lean_Syntax_isOfKind(v___x_809_, v___x_793_);
if (v___x_810_ == 0)
{
lean_object* v___x_811_; lean_object* v___x_812_; 
lean_dec(v___x_809_);
lean_dec(v___x_804_);
lean_dec(v___x_798_);
v___x_811_ = lean_box(0);
v___x_812_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_812_, 0, v___x_811_);
lean_ctor_set(v___x_812_, 1, v_a_792_);
return v___x_812_;
}
else
{
lean_object* v___x_813_; lean_object* v___x_814_; uint8_t v___x_815_; 
v___x_813_ = l_Lean_Syntax_getArg(v___x_809_, v___x_797_);
v___x_814_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_815_ = l_Lean_Syntax_matchesIdent(v___x_813_, v___x_814_);
lean_dec(v___x_813_);
if (v___x_815_ == 0)
{
lean_object* v___x_816_; lean_object* v___x_817_; 
lean_dec(v___x_809_);
lean_dec(v___x_804_);
lean_dec(v___x_798_);
v___x_816_ = lean_box(0);
v___x_817_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_817_, 0, v___x_816_);
lean_ctor_set(v___x_817_, 1, v_a_792_);
return v___x_817_;
}
else
{
lean_object* v___x_818_; lean_object* v___x_819_; uint8_t v___x_820_; 
v___x_818_ = l_Lean_Syntax_getArg(v___x_809_, v___x_803_);
lean_dec(v___x_809_);
v___x_819_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_818_);
v___x_820_ = l_Lean_Syntax_matchesNull(v___x_818_, v___x_819_);
if (v___x_820_ == 0)
{
lean_object* v___x_821_; lean_object* v___x_822_; 
lean_dec(v___x_818_);
lean_dec(v___x_804_);
lean_dec(v___x_798_);
v___x_821_ = lean_box(0);
v___x_822_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_822_, 0, v___x_821_);
lean_ctor_set(v___x_822_, 1, v_a_792_);
return v___x_822_;
}
else
{
lean_object* v___x_823_; lean_object* v___x_824_; uint8_t v___x_825_; 
v___x_823_ = l_Lean_Syntax_getArg(v___x_818_, v___x_797_);
v___x_824_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_825_ = l_Lean_Syntax_matchesIdent(v___x_823_, v___x_824_);
lean_dec(v___x_823_);
if (v___x_825_ == 0)
{
lean_object* v___x_826_; lean_object* v___x_827_; 
lean_dec(v___x_818_);
lean_dec(v___x_804_);
lean_dec(v___x_798_);
v___x_826_ = lean_box(0);
v___x_827_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_827_, 0, v___x_826_);
lean_ctor_set(v___x_827_, 1, v_a_792_);
return v___x_827_;
}
else
{
lean_object* v___x_828_; lean_object* v___x_829_; uint8_t v___x_830_; 
v___x_828_ = l_Lean_Syntax_getArg(v___x_818_, v___x_803_);
v___x_829_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_830_ = l_Lean_Syntax_matchesIdent(v___x_828_, v___x_829_);
lean_dec(v___x_828_);
if (v___x_830_ == 0)
{
lean_object* v___x_831_; lean_object* v___x_832_; 
lean_dec(v___x_818_);
lean_dec(v___x_804_);
lean_dec(v___x_798_);
v___x_831_ = lean_box(0);
v___x_832_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_832_, 0, v___x_831_);
lean_ctor_set(v___x_832_, 1, v_a_792_);
return v___x_832_;
}
else
{
lean_object* v___x_833_; lean_object* v___x_834_; lean_object* v___x_835_; uint8_t v___x_836_; 
v___x_833_ = l_Lean_Syntax_getArg(v___x_818_, v___x_805_);
lean_dec(v___x_818_);
v___x_834_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_835_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_836_ = l_Lean_Syntax_matchesLit(v___x_833_, v___x_834_, v___x_835_);
lean_dec(v___x_833_);
if (v___x_836_ == 0)
{
lean_object* v___x_837_; lean_object* v___x_838_; 
lean_dec(v___x_804_);
lean_dec(v___x_798_);
v___x_837_ = lean_box(0);
v___x_838_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_838_, 0, v___x_837_);
lean_ctor_set(v___x_838_, 1, v_a_792_);
return v___x_838_;
}
else
{
lean_object* v___x_839_; uint8_t v___x_840_; 
v___x_839_ = l_Lean_Syntax_getArg(v___x_804_, v___x_803_);
lean_dec(v___x_804_);
lean_inc(v___x_839_);
v___x_840_ = l_Lean_Syntax_isOfKind(v___x_839_, v___x_793_);
if (v___x_840_ == 0)
{
lean_object* v___x_841_; lean_object* v___x_842_; 
lean_dec(v___x_839_);
lean_dec(v___x_798_);
v___x_841_ = lean_box(0);
v___x_842_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_842_, 0, v___x_841_);
lean_ctor_set(v___x_842_, 1, v_a_792_);
return v___x_842_;
}
else
{
lean_object* v___x_843_; lean_object* v___x_844_; uint8_t v___x_845_; 
v___x_843_ = l_Lean_Syntax_getArg(v___x_839_, v___x_797_);
v___x_844_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
v___x_845_ = l_Lean_Syntax_matchesIdent(v___x_843_, v___x_844_);
lean_dec(v___x_843_);
if (v___x_845_ == 0)
{
lean_object* v___x_846_; lean_object* v___x_847_; 
lean_dec(v___x_839_);
lean_dec(v___x_798_);
v___x_846_ = lean_box(0);
v___x_847_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_847_, 0, v___x_846_);
lean_ctor_set(v___x_847_, 1, v_a_792_);
return v___x_847_;
}
else
{
lean_object* v___x_848_; lean_object* v___x_849_; uint8_t v___x_850_; 
v___x_848_ = l_Lean_Syntax_getArg(v___x_839_, v___x_803_);
lean_dec(v___x_839_);
v___x_849_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_848_);
v___x_850_ = l_Lean_Syntax_matchesNull(v___x_848_, v___x_849_);
if (v___x_850_ == 0)
{
lean_object* v___x_851_; lean_object* v___x_852_; 
lean_dec(v___x_848_);
lean_dec(v___x_798_);
v___x_851_ = lean_box(0);
v___x_852_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_852_, 0, v___x_851_);
lean_ctor_set(v___x_852_, 1, v_a_792_);
return v___x_852_;
}
else
{
lean_object* v___x_853_; lean_object* v___x_854_; uint8_t v___x_855_; 
v___x_853_ = l_Lean_Syntax_getArg(v___x_848_, v___x_797_);
v___x_854_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
lean_inc(v___x_853_);
v___x_855_ = l_Lean_Syntax_isOfKind(v___x_853_, v___x_854_);
if (v___x_855_ == 0)
{
lean_object* v___x_856_; lean_object* v___x_857_; 
lean_dec(v___x_853_);
lean_dec(v___x_848_);
lean_dec(v___x_798_);
v___x_856_ = lean_box(0);
v___x_857_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_857_, 0, v___x_856_);
lean_ctor_set(v___x_857_, 1, v_a_792_);
return v___x_857_;
}
else
{
lean_object* v___x_858_; lean_object* v___x_859_; uint8_t v___x_860_; 
v___x_858_ = l_Lean_Syntax_getArg(v___x_853_, v___x_803_);
v___x_859_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_860_ = l_Lean_Syntax_matchesIdent(v___x_858_, v___x_859_);
lean_dec(v___x_858_);
if (v___x_860_ == 0)
{
lean_object* v___x_861_; lean_object* v___x_862_; 
lean_dec(v___x_853_);
lean_dec(v___x_848_);
lean_dec(v___x_798_);
v___x_861_ = lean_box(0);
v___x_862_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_862_, 0, v___x_861_);
lean_ctor_set(v___x_862_, 1, v_a_792_);
return v___x_862_;
}
else
{
lean_object* v___x_863_; uint8_t v___x_864_; 
v___x_863_ = l_Lean_Syntax_getArg(v___x_853_, v___x_819_);
lean_dec(v___x_853_);
v___x_864_ = l_Lean_Syntax_matchesLit(v___x_863_, v___x_834_, v___x_835_);
lean_dec(v___x_863_);
if (v___x_864_ == 0)
{
lean_object* v___x_865_; lean_object* v___x_866_; 
lean_dec(v___x_848_);
lean_dec(v___x_798_);
v___x_865_ = lean_box(0);
v___x_866_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_866_, 0, v___x_865_);
lean_ctor_set(v___x_866_, 1, v_a_792_);
return v___x_866_;
}
else
{
lean_object* v___x_867_; lean_object* v___x_868_; uint8_t v___x_869_; 
v___x_867_ = l_Lean_Syntax_getArg(v___x_848_, v___x_803_);
v___x_868_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_869_ = l_Lean_Syntax_matchesIdent(v___x_867_, v___x_868_);
lean_dec(v___x_867_);
if (v___x_869_ == 0)
{
lean_object* v___x_870_; lean_object* v___x_871_; 
lean_dec(v___x_848_);
lean_dec(v___x_798_);
v___x_870_ = lean_box(0);
v___x_871_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_871_, 0, v___x_870_);
lean_ctor_set(v___x_871_, 1, v_a_792_);
return v___x_871_;
}
else
{
lean_object* v___x_872_; lean_object* v___x_873_; uint8_t v___x_874_; 
v___x_872_ = l_Lean_Syntax_getArg(v___x_848_, v___x_805_);
v___x_873_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_874_ = l_Lean_Syntax_matchesIdent(v___x_872_, v___x_873_);
lean_dec(v___x_872_);
if (v___x_874_ == 0)
{
lean_object* v___x_875_; lean_object* v___x_876_; 
lean_dec(v___x_848_);
lean_dec(v___x_798_);
v___x_875_ = lean_box(0);
v___x_876_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_876_, 0, v___x_875_);
lean_ctor_set(v___x_876_, 1, v_a_792_);
return v___x_876_;
}
else
{
lean_object* v___x_877_; uint8_t v___x_878_; 
v___x_877_ = l_Lean_Syntax_getArg(v___x_848_, v___x_819_);
lean_dec(v___x_848_);
lean_inc(v___x_877_);
v___x_878_ = l_Lean_Syntax_isOfKind(v___x_877_, v___x_793_);
if (v___x_878_ == 0)
{
lean_object* v___x_879_; lean_object* v___x_880_; 
lean_dec(v___x_877_);
lean_dec(v___x_798_);
v___x_879_ = lean_box(0);
v___x_880_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_880_, 0, v___x_879_);
lean_ctor_set(v___x_880_, 1, v_a_792_);
return v___x_880_;
}
else
{
lean_object* v___x_881_; lean_object* v___x_882_; uint8_t v___x_883_; 
v___x_881_ = l_Lean_Syntax_getArg(v___x_877_, v___x_797_);
v___x_882_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_883_ = l_Lean_Syntax_matchesIdent(v___x_881_, v___x_882_);
lean_dec(v___x_881_);
if (v___x_883_ == 0)
{
lean_object* v___x_884_; lean_object* v___x_885_; 
lean_dec(v___x_877_);
lean_dec(v___x_798_);
v___x_884_ = lean_box(0);
v___x_885_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_885_, 0, v___x_884_);
lean_ctor_set(v___x_885_, 1, v_a_792_);
return v___x_885_;
}
else
{
lean_object* v___x_886_; uint8_t v___x_887_; 
v___x_886_ = l_Lean_Syntax_getArg(v___x_877_, v___x_803_);
lean_dec(v___x_877_);
lean_inc(v___x_886_);
v___x_887_ = l_Lean_Syntax_matchesNull(v___x_886_, v___x_803_);
if (v___x_887_ == 0)
{
lean_object* v___x_888_; lean_object* v___x_889_; 
lean_dec(v___x_886_);
lean_dec(v___x_798_);
v___x_888_ = lean_box(0);
v___x_889_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_889_, 0, v___x_888_);
lean_ctor_set(v___x_889_, 1, v_a_792_);
return v___x_889_;
}
else
{
lean_object* v___x_890_; lean_object* v___x_891_; uint8_t v___x_892_; 
v___x_890_ = l_Lean_Syntax_getArg(v___x_886_, v___x_797_);
lean_dec(v___x_886_);
v___x_891_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_892_ = l_Lean_Syntax_matchesIdent(v___x_890_, v___x_891_);
lean_dec(v___x_890_);
if (v___x_892_ == 0)
{
lean_object* v___x_893_; lean_object* v___x_894_; 
lean_dec(v___x_798_);
v___x_893_ = lean_box(0);
v___x_894_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_894_, 0, v___x_893_);
lean_ctor_set(v___x_894_, 1, v_a_792_);
return v___x_894_;
}
else
{
lean_object* v_ref_895_; uint8_t v___x_896_; lean_object* v___x_897_; lean_object* v___x_898_; lean_object* v___x_899_; lean_object* v___x_900_; lean_object* v___x_901_; lean_object* v___x_902_; 
v_ref_895_ = l_Lean_replaceRef(v___x_798_, v_a_791_);
lean_dec(v___x_798_);
v___x_896_ = 0;
v___x_897_ = l_Lean_SourceInfo_fromRef(v_ref_895_, v___x_896_);
lean_dec(v_ref_895_);
v___x_898_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__1));
v___x_899_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termZZ___closed__2));
lean_inc(v___x_897_);
v___x_900_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_900_, 0, v___x_897_);
lean_ctor_set(v___x_900_, 1, v___x_899_);
v___x_901_ = l_Lean_Syntax_node1(v___x_897_, v___x_898_, v___x_900_);
v___x_902_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_902_, 0, v___x_901_);
lean_ctor_set(v___x_902_, 1, v_a_792_);
return v___x_902_;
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
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__RE__ZF__1___boxed(lean_object* v_x_903_, lean_object* v_a_904_, lean_object* v_a_905_){
_start:
{
lean_object* v_res_906_; 
v_res_906_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__RE__ZF__1(v_x_903_, v_a_904_, v_a_905_);
lean_dec(v_a_904_);
return v_res_906_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__1(void){
_start:
{
lean_object* v___x_920_; lean_object* v___x_921_; 
v___x_920_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__0));
v___x_921_ = l_String_toRawSubstring_x27(v___x_920_);
return v___x_921_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1(lean_object* v_x_936_, lean_object* v_a_937_, lean_object* v_a_938_){
_start:
{
lean_object* v___x_939_; lean_object* v___x_940_; uint8_t v___x_941_; 
v___x_939_ = lean_box(0);
v___x_940_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__1));
v___x_941_ = l_Lean_Syntax_isOfKind(v_x_936_, v___x_940_);
if (v___x_941_ == 0)
{
lean_object* v___x_942_; lean_object* v___x_943_; 
v___x_942_ = lean_box(1);
v___x_943_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_943_, 0, v___x_942_);
lean_ctor_set(v___x_943_, 1, v_a_938_);
return v___x_943_;
}
else
{
lean_object* v_quotContext_944_; lean_object* v_currMacroScope_945_; lean_object* v_ref_946_; uint8_t v___x_947_; lean_object* v___x_948_; lean_object* v___x_949_; lean_object* v___x_950_; lean_object* v___x_951_; lean_object* v___x_952_; lean_object* v___x_953_; lean_object* v___x_954_; lean_object* v___x_955_; lean_object* v___x_956_; lean_object* v___x_957_; lean_object* v___x_958_; lean_object* v___x_959_; lean_object* v___x_960_; lean_object* v___x_961_; lean_object* v___x_962_; lean_object* v___x_963_; lean_object* v___x_964_; lean_object* v___x_965_; lean_object* v___x_966_; lean_object* v___x_967_; lean_object* v___x_968_; lean_object* v___x_969_; lean_object* v___x_970_; lean_object* v___x_971_; lean_object* v___x_972_; lean_object* v___x_973_; lean_object* v___x_974_; lean_object* v___x_975_; lean_object* v___x_976_; lean_object* v___x_977_; lean_object* v___x_978_; lean_object* v___x_979_; lean_object* v___x_980_; lean_object* v___x_981_; lean_object* v___x_982_; lean_object* v___x_983_; lean_object* v___x_984_; lean_object* v___x_985_; lean_object* v___x_986_; lean_object* v___x_987_; lean_object* v___x_988_; lean_object* v___x_989_; lean_object* v___x_990_; lean_object* v___x_991_; lean_object* v___x_992_; lean_object* v___x_993_; 
v_quotContext_944_ = lean_ctor_get(v_a_937_, 1);
v_currMacroScope_945_ = lean_ctor_get(v_a_937_, 2);
v_ref_946_ = lean_ctor_get(v_a_937_, 5);
v___x_947_ = 0;
v___x_948_ = l_Lean_SourceInfo_fromRef(v_ref_946_, v___x_947_);
v___x_949_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
v___x_950_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__1);
v___x_951_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__2));
lean_inc_n(v_currMacroScope_945_, 5);
lean_inc_n(v_quotContext_944_, 5);
v___x_952_ = l_Lean_addMacroScope(v_quotContext_944_, v___x_951_, v_currMacroScope_945_);
v___x_953_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___closed__5));
lean_inc_n(v___x_948_, 15);
v___x_954_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_954_, 0, v___x_948_);
lean_ctor_set(v___x_954_, 1, v___x_950_);
lean_ctor_set(v___x_954_, 2, v___x_952_);
lean_ctor_set(v___x_954_, 3, v___x_953_);
v___x_955_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12));
v___x_956_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45));
v___x_957_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47));
v___x_958_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8));
v___x_959_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_959_, 0, v___x_948_);
lean_ctor_set(v___x_959_, 1, v___x_958_);
v___x_960_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49));
v___x_961_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51);
v___x_962_ = l_Lean_addMacroScope(v_quotContext_944_, v___x_939_, v_currMacroScope_945_);
v___x_963_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__67));
v___x_964_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_964_, 0, v___x_948_);
lean_ctor_set(v___x_964_, 1, v___x_961_);
lean_ctor_set(v___x_964_, 2, v___x_962_);
lean_ctor_set(v___x_964_, 3, v___x_963_);
v___x_965_ = l_Lean_Syntax_node1(v___x_948_, v___x_960_, v___x_964_);
v___x_966_ = l_Lean_Syntax_node2(v___x_948_, v___x_957_, v___x_959_, v___x_965_);
v___x_967_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6);
v___x_968_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_969_ = l_Lean_addMacroScope(v_quotContext_944_, v___x_968_, v_currMacroScope_945_);
v___x_970_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__10));
v___x_971_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_971_, 0, v___x_948_);
lean_ctor_set(v___x_971_, 1, v___x_967_);
lean_ctor_set(v___x_971_, 2, v___x_969_);
lean_ctor_set(v___x_971_, 3, v___x_970_);
v___x_972_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14);
v___x_973_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_974_ = l_Lean_addMacroScope(v_quotContext_944_, v___x_973_, v_currMacroScope_945_);
v___x_975_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__30));
v___x_976_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_976_, 0, v___x_948_);
lean_ctor_set(v___x_976_, 1, v___x_972_);
lean_ctor_set(v___x_976_, 2, v___x_974_);
lean_ctor_set(v___x_976_, 3, v___x_975_);
v___x_977_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32);
v___x_978_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_979_ = l_Lean_addMacroScope(v_quotContext_944_, v___x_978_, v_currMacroScope_945_);
v___x_980_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__45));
v___x_981_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_981_, 0, v___x_948_);
lean_ctor_set(v___x_981_, 1, v___x_977_);
lean_ctor_set(v___x_981_, 2, v___x_979_);
lean_ctor_set(v___x_981_, 3, v___x_980_);
v___x_982_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_983_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_984_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_984_, 0, v___x_948_);
lean_ctor_set(v___x_984_, 1, v___x_983_);
v___x_985_ = l_Lean_Syntax_node1(v___x_948_, v___x_982_, v___x_984_);
v___x_986_ = l_Lean_Syntax_node3(v___x_948_, v___x_955_, v___x_976_, v___x_981_, v___x_985_);
v___x_987_ = l_Lean_Syntax_node2(v___x_948_, v___x_949_, v___x_971_, v___x_986_);
v___x_988_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13));
v___x_989_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_989_, 0, v___x_948_);
lean_ctor_set(v___x_989_, 1, v___x_988_);
v___x_990_ = l_Lean_Syntax_node3(v___x_948_, v___x_956_, v___x_966_, v___x_987_, v___x_989_);
v___x_991_ = l_Lean_Syntax_node1(v___x_948_, v___x_955_, v___x_990_);
v___x_992_ = l_Lean_Syntax_node2(v___x_948_, v___x_949_, v___x_954_, v___x_991_);
v___x_993_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_993_, 0, v___x_992_);
lean_ctor_set(v___x_993_, 1, v_a_938_);
return v___x_993_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1___boxed(lean_object* v_x_994_, lean_object* v_a_995_, lean_object* v_a_996_){
_start:
{
lean_object* v_res_997_; 
v_res_997_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termEV__1(v_x_994_, v_a_995_, v_a_996_);
lean_dec_ref(v_a_995_);
return v_res_997_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__ev__1(lean_object* v_x_998_, lean_object* v_a_999_, lean_object* v_a_1000_){
_start:
{
lean_object* v___x_1001_; uint8_t v___x_1002_; 
v___x_1001_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
lean_inc(v_x_998_);
v___x_1002_ = l_Lean_Syntax_isOfKind(v_x_998_, v___x_1001_);
if (v___x_1002_ == 0)
{
lean_object* v___x_1003_; lean_object* v___x_1004_; 
lean_dec(v_x_998_);
v___x_1003_ = lean_box(0);
v___x_1004_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1004_, 0, v___x_1003_);
lean_ctor_set(v___x_1004_, 1, v_a_1000_);
return v___x_1004_;
}
else
{
lean_object* v___x_1005_; lean_object* v___x_1006_; lean_object* v___x_1007_; uint8_t v___x_1008_; 
v___x_1005_ = lean_unsigned_to_nat(0u);
v___x_1006_ = l_Lean_Syntax_getArg(v_x_998_, v___x_1005_);
v___x_1007_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1));
lean_inc(v___x_1006_);
v___x_1008_ = l_Lean_Syntax_isOfKind(v___x_1006_, v___x_1007_);
if (v___x_1008_ == 0)
{
lean_object* v___x_1009_; lean_object* v___x_1010_; 
lean_dec(v___x_1006_);
lean_dec(v_x_998_);
v___x_1009_ = lean_box(0);
v___x_1010_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1010_, 0, v___x_1009_);
lean_ctor_set(v___x_1010_, 1, v_a_1000_);
return v___x_1010_;
}
else
{
lean_object* v___x_1011_; lean_object* v___x_1012_; uint8_t v___x_1013_; 
v___x_1011_ = lean_unsigned_to_nat(1u);
v___x_1012_ = l_Lean_Syntax_getArg(v_x_998_, v___x_1011_);
lean_dec(v_x_998_);
lean_inc(v___x_1012_);
v___x_1013_ = l_Lean_Syntax_matchesNull(v___x_1012_, v___x_1011_);
if (v___x_1013_ == 0)
{
lean_object* v___x_1014_; lean_object* v___x_1015_; 
lean_dec(v___x_1012_);
lean_dec(v___x_1006_);
v___x_1014_ = lean_box(0);
v___x_1015_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1015_, 0, v___x_1014_);
lean_ctor_set(v___x_1015_, 1, v_a_1000_);
return v___x_1015_;
}
else
{
lean_object* v___x_1016_; uint8_t v___x_1017_; 
v___x_1016_ = l_Lean_Syntax_getArg(v___x_1012_, v___x_1005_);
lean_dec(v___x_1012_);
lean_inc(v___x_1016_);
v___x_1017_ = l_Lean_Syntax_isOfKind(v___x_1016_, v___x_1001_);
if (v___x_1017_ == 0)
{
lean_object* v___x_1018_; lean_object* v___x_1019_; 
lean_dec(v___x_1016_);
lean_dec(v___x_1006_);
v___x_1018_ = lean_box(0);
v___x_1019_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1019_, 0, v___x_1018_);
lean_ctor_set(v___x_1019_, 1, v_a_1000_);
return v___x_1019_;
}
else
{
lean_object* v___x_1020_; lean_object* v___x_1021_; uint8_t v___x_1022_; 
v___x_1020_ = l_Lean_Syntax_getArg(v___x_1016_, v___x_1005_);
v___x_1021_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_1022_ = l_Lean_Syntax_matchesIdent(v___x_1020_, v___x_1021_);
lean_dec(v___x_1020_);
if (v___x_1022_ == 0)
{
lean_object* v___x_1023_; lean_object* v___x_1024_; 
lean_dec(v___x_1016_);
lean_dec(v___x_1006_);
v___x_1023_ = lean_box(0);
v___x_1024_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1024_, 0, v___x_1023_);
lean_ctor_set(v___x_1024_, 1, v_a_1000_);
return v___x_1024_;
}
else
{
lean_object* v___x_1025_; lean_object* v___x_1026_; uint8_t v___x_1027_; 
v___x_1025_ = l_Lean_Syntax_getArg(v___x_1016_, v___x_1011_);
lean_dec(v___x_1016_);
v___x_1026_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_1025_);
v___x_1027_ = l_Lean_Syntax_matchesNull(v___x_1025_, v___x_1026_);
if (v___x_1027_ == 0)
{
lean_object* v___x_1028_; lean_object* v___x_1029_; 
lean_dec(v___x_1025_);
lean_dec(v___x_1006_);
v___x_1028_ = lean_box(0);
v___x_1029_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1029_, 0, v___x_1028_);
lean_ctor_set(v___x_1029_, 1, v_a_1000_);
return v___x_1029_;
}
else
{
lean_object* v___x_1030_; lean_object* v___x_1031_; uint8_t v___x_1032_; 
v___x_1030_ = l_Lean_Syntax_getArg(v___x_1025_, v___x_1005_);
v___x_1031_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_1032_ = l_Lean_Syntax_matchesIdent(v___x_1030_, v___x_1031_);
lean_dec(v___x_1030_);
if (v___x_1032_ == 0)
{
lean_object* v___x_1033_; lean_object* v___x_1034_; 
lean_dec(v___x_1025_);
lean_dec(v___x_1006_);
v___x_1033_ = lean_box(0);
v___x_1034_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1034_, 0, v___x_1033_);
lean_ctor_set(v___x_1034_, 1, v_a_1000_);
return v___x_1034_;
}
else
{
lean_object* v___x_1035_; lean_object* v___x_1036_; uint8_t v___x_1037_; 
v___x_1035_ = l_Lean_Syntax_getArg(v___x_1025_, v___x_1011_);
v___x_1036_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_1037_ = l_Lean_Syntax_matchesIdent(v___x_1035_, v___x_1036_);
lean_dec(v___x_1035_);
if (v___x_1037_ == 0)
{
lean_object* v___x_1038_; lean_object* v___x_1039_; 
lean_dec(v___x_1025_);
lean_dec(v___x_1006_);
v___x_1038_ = lean_box(0);
v___x_1039_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1039_, 0, v___x_1038_);
lean_ctor_set(v___x_1039_, 1, v_a_1000_);
return v___x_1039_;
}
else
{
lean_object* v___x_1040_; lean_object* v___x_1041_; lean_object* v___x_1042_; lean_object* v___x_1043_; uint8_t v___x_1044_; 
v___x_1040_ = lean_unsigned_to_nat(2u);
v___x_1041_ = l_Lean_Syntax_getArg(v___x_1025_, v___x_1040_);
lean_dec(v___x_1025_);
v___x_1042_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_1043_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_1044_ = l_Lean_Syntax_matchesLit(v___x_1041_, v___x_1042_, v___x_1043_);
lean_dec(v___x_1041_);
if (v___x_1044_ == 0)
{
lean_object* v___x_1045_; lean_object* v___x_1046_; 
lean_dec(v___x_1006_);
v___x_1045_ = lean_box(0);
v___x_1046_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1046_, 0, v___x_1045_);
lean_ctor_set(v___x_1046_, 1, v_a_1000_);
return v___x_1046_;
}
else
{
lean_object* v_ref_1047_; uint8_t v___x_1048_; lean_object* v___x_1049_; lean_object* v___x_1050_; lean_object* v___x_1051_; lean_object* v___x_1052_; lean_object* v___x_1053_; lean_object* v___x_1054_; 
v_ref_1047_ = l_Lean_replaceRef(v___x_1006_, v_a_999_);
lean_dec(v___x_1006_);
v___x_1048_ = 0;
v___x_1049_ = l_Lean_SourceInfo_fromRef(v_ref_1047_, v___x_1048_);
lean_dec(v_ref_1047_);
v___x_1050_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__1));
v___x_1051_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termEV___closed__2));
lean_inc(v___x_1049_);
v___x_1052_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1052_, 0, v___x_1049_);
lean_ctor_set(v___x_1052_, 1, v___x_1051_);
v___x_1053_ = l_Lean_Syntax_node1(v___x_1049_, v___x_1050_, v___x_1052_);
v___x_1054_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1054_, 0, v___x_1053_);
lean_ctor_set(v___x_1054_, 1, v_a_1000_);
return v___x_1054_;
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
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__ev__1___boxed(lean_object* v_x_1055_, lean_object* v_a_1056_, lean_object* v_a_1057_){
_start:
{
lean_object* v_res_1058_; 
v_res_1058_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__ev__1(v_x_1055_, v_a_1056_, v_a_1057_);
lean_dec(v_a_1056_);
return v_res_1058_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__1(void){
_start:
{
lean_object* v___x_1072_; lean_object* v___x_1073_; 
v___x_1072_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__0));
v___x_1073_ = l_String_toRawSubstring_x27(v___x_1072_);
return v___x_1073_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1(lean_object* v_x_1088_, lean_object* v_a_1089_, lean_object* v_a_1090_){
_start:
{
lean_object* v___x_1091_; lean_object* v___x_1092_; uint8_t v___x_1093_; 
v___x_1091_ = lean_box(0);
v___x_1092_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__1));
v___x_1093_ = l_Lean_Syntax_isOfKind(v_x_1088_, v___x_1092_);
if (v___x_1093_ == 0)
{
lean_object* v___x_1094_; lean_object* v___x_1095_; 
v___x_1094_ = lean_box(1);
v___x_1095_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1095_, 0, v___x_1094_);
lean_ctor_set(v___x_1095_, 1, v_a_1090_);
return v___x_1095_;
}
else
{
lean_object* v_quotContext_1096_; lean_object* v_currMacroScope_1097_; lean_object* v_ref_1098_; uint8_t v___x_1099_; lean_object* v___x_1100_; lean_object* v___x_1101_; lean_object* v___x_1102_; lean_object* v___x_1103_; lean_object* v___x_1104_; lean_object* v___x_1105_; lean_object* v___x_1106_; lean_object* v___x_1107_; lean_object* v___x_1108_; lean_object* v___x_1109_; lean_object* v___x_1110_; lean_object* v___x_1111_; lean_object* v___x_1112_; lean_object* v___x_1113_; lean_object* v___x_1114_; lean_object* v___x_1115_; lean_object* v___x_1116_; lean_object* v___x_1117_; lean_object* v___x_1118_; lean_object* v___x_1119_; lean_object* v___x_1120_; lean_object* v___x_1121_; lean_object* v___x_1122_; lean_object* v___x_1123_; lean_object* v___x_1124_; lean_object* v___x_1125_; lean_object* v___x_1126_; lean_object* v___x_1127_; lean_object* v___x_1128_; lean_object* v___x_1129_; lean_object* v___x_1130_; lean_object* v___x_1131_; lean_object* v___x_1132_; lean_object* v___x_1133_; lean_object* v___x_1134_; lean_object* v___x_1135_; lean_object* v___x_1136_; lean_object* v___x_1137_; lean_object* v___x_1138_; lean_object* v___x_1139_; lean_object* v___x_1140_; lean_object* v___x_1141_; lean_object* v___x_1142_; lean_object* v___x_1143_; lean_object* v___x_1144_; lean_object* v___x_1145_; lean_object* v___x_1146_; lean_object* v___x_1147_; lean_object* v___x_1148_; lean_object* v___x_1149_; lean_object* v___x_1150_; lean_object* v___x_1151_; lean_object* v___x_1152_; lean_object* v___x_1153_; lean_object* v___x_1154_; lean_object* v___x_1155_; lean_object* v___x_1156_; lean_object* v___x_1157_; lean_object* v___x_1158_; lean_object* v___x_1159_; lean_object* v___x_1160_; lean_object* v___x_1161_; lean_object* v___x_1162_; lean_object* v___x_1163_; lean_object* v___x_1164_; lean_object* v___x_1165_; lean_object* v___x_1166_; lean_object* v___x_1167_; lean_object* v___x_1168_; lean_object* v___x_1169_; lean_object* v___x_1170_; lean_object* v___x_1171_; lean_object* v___x_1172_; lean_object* v___x_1173_; lean_object* v___x_1174_; lean_object* v___x_1175_; lean_object* v___x_1176_; lean_object* v___x_1177_; lean_object* v___x_1178_; lean_object* v___x_1179_; lean_object* v___x_1180_; lean_object* v___x_1181_; lean_object* v___x_1182_; lean_object* v___x_1183_; lean_object* v___x_1184_; lean_object* v___x_1185_; 
v_quotContext_1096_ = lean_ctor_get(v_a_1089_, 1);
v_currMacroScope_1097_ = lean_ctor_get(v_a_1089_, 2);
v_ref_1098_ = lean_ctor_get(v_a_1089_, 5);
v___x_1099_ = 0;
v___x_1100_ = l_Lean_SourceInfo_fromRef(v_ref_1098_, v___x_1099_);
v___x_1101_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
v___x_1102_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__1);
v___x_1103_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__2));
lean_inc_n(v_currMacroScope_1097_, 11);
lean_inc_n(v_quotContext_1096_, 11);
v___x_1104_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1103_, v_currMacroScope_1097_);
v___x_1105_ = lean_box(0);
v___x_1106_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___closed__5));
lean_inc_n(v___x_1100_, 29);
v___x_1107_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1107_, 0, v___x_1100_);
lean_ctor_set(v___x_1107_, 1, v___x_1102_);
lean_ctor_set(v___x_1107_, 2, v___x_1104_);
lean_ctor_set(v___x_1107_, 3, v___x_1106_);
v___x_1108_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12));
v___x_1109_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45));
v___x_1110_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47));
v___x_1111_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8));
v___x_1112_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1112_, 0, v___x_1100_);
lean_ctor_set(v___x_1112_, 1, v___x_1111_);
v___x_1113_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49));
v___x_1114_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51);
v___x_1115_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1091_, v_currMacroScope_1097_);
v___x_1116_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__67));
v___x_1117_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1117_, 0, v___x_1100_);
lean_ctor_set(v___x_1117_, 1, v___x_1114_);
lean_ctor_set(v___x_1117_, 2, v___x_1115_);
lean_ctor_set(v___x_1117_, 3, v___x_1116_);
v___x_1118_ = l_Lean_Syntax_node1(v___x_1100_, v___x_1113_, v___x_1117_);
lean_inc_ref(v___x_1112_);
v___x_1119_ = l_Lean_Syntax_node2(v___x_1100_, v___x_1110_, v___x_1112_, v___x_1118_);
v___x_1120_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6);
v___x_1121_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_1122_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1121_, v_currMacroScope_1097_);
v___x_1123_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__10));
v___x_1124_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1124_, 0, v___x_1100_);
lean_ctor_set(v___x_1124_, 1, v___x_1120_);
lean_ctor_set(v___x_1124_, 2, v___x_1122_);
lean_ctor_set(v___x_1124_, 3, v___x_1123_);
v___x_1125_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14);
v___x_1126_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_1127_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1126_, v_currMacroScope_1097_);
v___x_1128_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__30));
v___x_1129_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1129_, 0, v___x_1100_);
lean_ctor_set(v___x_1129_, 1, v___x_1125_);
lean_ctor_set(v___x_1129_, 2, v___x_1127_);
lean_ctor_set(v___x_1129_, 3, v___x_1128_);
v___x_1130_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32);
v___x_1131_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_1132_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1131_, v_currMacroScope_1097_);
v___x_1133_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__45));
v___x_1134_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1134_, 0, v___x_1100_);
lean_ctor_set(v___x_1134_, 1, v___x_1130_);
lean_ctor_set(v___x_1134_, 2, v___x_1132_);
lean_ctor_set(v___x_1134_, 3, v___x_1133_);
v___x_1135_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_1136_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_1137_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1137_, 0, v___x_1100_);
lean_ctor_set(v___x_1137_, 1, v___x_1136_);
v___x_1138_ = l_Lean_Syntax_node1(v___x_1100_, v___x_1135_, v___x_1137_);
lean_inc(v___x_1138_);
v___x_1139_ = l_Lean_Syntax_node3(v___x_1100_, v___x_1108_, v___x_1129_, v___x_1134_, v___x_1138_);
v___x_1140_ = l_Lean_Syntax_node2(v___x_1100_, v___x_1101_, v___x_1124_, v___x_1139_);
v___x_1141_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13));
v___x_1142_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1142_, 0, v___x_1100_);
lean_ctor_set(v___x_1142_, 1, v___x_1141_);
lean_inc_ref_n(v___x_1142_, 3);
lean_inc_n(v___x_1119_, 2);
v___x_1143_ = l_Lean_Syntax_node3(v___x_1100_, v___x_1109_, v___x_1119_, v___x_1140_, v___x_1142_);
v___x_1144_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1);
v___x_1145_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
v___x_1146_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1145_, v_currMacroScope_1097_);
v___x_1147_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__5));
v___x_1148_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1148_, 0, v___x_1100_);
lean_ctor_set(v___x_1148_, 1, v___x_1144_);
lean_ctor_set(v___x_1148_, 2, v___x_1146_);
lean_ctor_set(v___x_1148_, 3, v___x_1147_);
v___x_1149_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
v___x_1150_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10);
v___x_1151_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_1152_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1151_, v_currMacroScope_1097_);
v___x_1153_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1153_, 0, v___x_1100_);
lean_ctor_set(v___x_1153_, 1, v___x_1150_);
lean_ctor_set(v___x_1153_, 2, v___x_1152_);
lean_ctor_set(v___x_1153_, 3, v___x_1105_);
v___x_1154_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__12));
v___x_1155_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1155_, 0, v___x_1100_);
lean_ctor_set(v___x_1155_, 1, v___x_1154_);
v___x_1156_ = l_Lean_Syntax_node5(v___x_1100_, v___x_1149_, v___x_1112_, v___x_1153_, v___x_1155_, v___x_1138_, v___x_1142_);
v___x_1157_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15);
v___x_1158_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_1159_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1158_, v_currMacroScope_1097_);
v___x_1160_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__28));
v___x_1161_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1161_, 0, v___x_1100_);
lean_ctor_set(v___x_1161_, 1, v___x_1157_);
lean_ctor_set(v___x_1161_, 2, v___x_1159_);
lean_ctor_set(v___x_1161_, 3, v___x_1160_);
v___x_1162_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30);
v___x_1163_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_1164_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1163_, v_currMacroScope_1097_);
v___x_1165_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__43));
v___x_1166_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1166_, 0, v___x_1100_);
lean_ctor_set(v___x_1166_, 1, v___x_1162_);
lean_ctor_set(v___x_1166_, 2, v___x_1164_);
lean_ctor_set(v___x_1166_, 3, v___x_1165_);
v___x_1167_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69);
v___x_1168_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_1169_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1168_, v_currMacroScope_1097_);
v___x_1170_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__75));
v___x_1171_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1171_, 0, v___x_1100_);
lean_ctor_set(v___x_1171_, 1, v___x_1167_);
lean_ctor_set(v___x_1171_, 2, v___x_1169_);
lean_ctor_set(v___x_1171_, 3, v___x_1170_);
v___x_1172_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77);
v___x_1173_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_1174_ = l_Lean_addMacroScope(v_quotContext_1096_, v___x_1173_, v_currMacroScope_1097_);
v___x_1175_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__90));
v___x_1176_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1176_, 0, v___x_1100_);
lean_ctor_set(v___x_1176_, 1, v___x_1172_);
lean_ctor_set(v___x_1176_, 2, v___x_1174_);
lean_ctor_set(v___x_1176_, 3, v___x_1175_);
v___x_1177_ = l_Lean_Syntax_node1(v___x_1100_, v___x_1108_, v___x_1176_);
v___x_1178_ = l_Lean_Syntax_node2(v___x_1100_, v___x_1101_, v___x_1171_, v___x_1177_);
v___x_1179_ = l_Lean_Syntax_node3(v___x_1100_, v___x_1109_, v___x_1119_, v___x_1178_, v___x_1142_);
v___x_1180_ = l_Lean_Syntax_node4(v___x_1100_, v___x_1108_, v___x_1156_, v___x_1161_, v___x_1166_, v___x_1179_);
v___x_1181_ = l_Lean_Syntax_node2(v___x_1100_, v___x_1101_, v___x_1148_, v___x_1180_);
v___x_1182_ = l_Lean_Syntax_node3(v___x_1100_, v___x_1109_, v___x_1119_, v___x_1181_, v___x_1142_);
v___x_1183_ = l_Lean_Syntax_node2(v___x_1100_, v___x_1108_, v___x_1143_, v___x_1182_);
v___x_1184_ = l_Lean_Syntax_node2(v___x_1100_, v___x_1101_, v___x_1107_, v___x_1183_);
v___x_1185_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1185_, 0, v___x_1184_);
lean_ctor_set(v___x_1185_, 1, v_a_1090_);
return v___x_1185_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1___boxed(lean_object* v_x_1186_, lean_object* v_a_1187_, lean_object* v_a_1188_){
_start:
{
lean_object* v_res_1189_; 
v_res_1189_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__term_u03b3__1(v_x_1186_, v_a_1187_, v_a_1188_);
lean_dec_ref(v_a_1187_);
return v_res_1189_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__gauss__1(lean_object* v_x_1190_, lean_object* v_a_1191_, lean_object* v_a_1192_){
_start:
{
lean_object* v___x_1193_; uint8_t v___x_1194_; 
v___x_1193_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
lean_inc(v_x_1190_);
v___x_1194_ = l_Lean_Syntax_isOfKind(v_x_1190_, v___x_1193_);
if (v___x_1194_ == 0)
{
lean_object* v___x_1195_; lean_object* v___x_1196_; 
lean_dec(v_x_1190_);
v___x_1195_ = lean_box(0);
v___x_1196_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1196_, 0, v___x_1195_);
lean_ctor_set(v___x_1196_, 1, v_a_1192_);
return v___x_1196_;
}
else
{
lean_object* v___x_1197_; lean_object* v___x_1198_; lean_object* v___x_1199_; uint8_t v___x_1200_; 
v___x_1197_ = lean_unsigned_to_nat(0u);
v___x_1198_ = l_Lean_Syntax_getArg(v_x_1190_, v___x_1197_);
v___x_1199_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1));
lean_inc(v___x_1198_);
v___x_1200_ = l_Lean_Syntax_isOfKind(v___x_1198_, v___x_1199_);
if (v___x_1200_ == 0)
{
lean_object* v___x_1201_; lean_object* v___x_1202_; 
lean_dec(v___x_1198_);
lean_dec(v_x_1190_);
v___x_1201_ = lean_box(0);
v___x_1202_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1202_, 0, v___x_1201_);
lean_ctor_set(v___x_1202_, 1, v_a_1192_);
return v___x_1202_;
}
else
{
lean_object* v___x_1203_; lean_object* v___x_1204_; lean_object* v___x_1205_; uint8_t v___x_1206_; 
v___x_1203_ = lean_unsigned_to_nat(1u);
v___x_1204_ = l_Lean_Syntax_getArg(v_x_1190_, v___x_1203_);
lean_dec(v_x_1190_);
v___x_1205_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_1204_);
v___x_1206_ = l_Lean_Syntax_matchesNull(v___x_1204_, v___x_1205_);
if (v___x_1206_ == 0)
{
lean_object* v___x_1207_; lean_object* v___x_1208_; 
lean_dec(v___x_1204_);
lean_dec(v___x_1198_);
v___x_1207_ = lean_box(0);
v___x_1208_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1208_, 0, v___x_1207_);
lean_ctor_set(v___x_1208_, 1, v_a_1192_);
return v___x_1208_;
}
else
{
lean_object* v___x_1209_; uint8_t v___x_1210_; 
v___x_1209_ = l_Lean_Syntax_getArg(v___x_1204_, v___x_1197_);
lean_inc(v___x_1209_);
v___x_1210_ = l_Lean_Syntax_isOfKind(v___x_1209_, v___x_1193_);
if (v___x_1210_ == 0)
{
lean_object* v___x_1211_; lean_object* v___x_1212_; 
lean_dec(v___x_1209_);
lean_dec(v___x_1204_);
lean_dec(v___x_1198_);
v___x_1211_ = lean_box(0);
v___x_1212_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1212_, 0, v___x_1211_);
lean_ctor_set(v___x_1212_, 1, v_a_1192_);
return v___x_1212_;
}
else
{
lean_object* v___x_1213_; lean_object* v___x_1214_; uint8_t v___x_1215_; 
v___x_1213_ = l_Lean_Syntax_getArg(v___x_1209_, v___x_1197_);
v___x_1214_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_1215_ = l_Lean_Syntax_matchesIdent(v___x_1213_, v___x_1214_);
lean_dec(v___x_1213_);
if (v___x_1215_ == 0)
{
lean_object* v___x_1216_; lean_object* v___x_1217_; 
lean_dec(v___x_1209_);
lean_dec(v___x_1204_);
lean_dec(v___x_1198_);
v___x_1216_ = lean_box(0);
v___x_1217_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1217_, 0, v___x_1216_);
lean_ctor_set(v___x_1217_, 1, v_a_1192_);
return v___x_1217_;
}
else
{
lean_object* v___x_1218_; lean_object* v___x_1219_; uint8_t v___x_1220_; 
v___x_1218_ = l_Lean_Syntax_getArg(v___x_1209_, v___x_1203_);
lean_dec(v___x_1209_);
v___x_1219_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_1218_);
v___x_1220_ = l_Lean_Syntax_matchesNull(v___x_1218_, v___x_1219_);
if (v___x_1220_ == 0)
{
lean_object* v___x_1221_; lean_object* v___x_1222_; 
lean_dec(v___x_1218_);
lean_dec(v___x_1204_);
lean_dec(v___x_1198_);
v___x_1221_ = lean_box(0);
v___x_1222_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1222_, 0, v___x_1221_);
lean_ctor_set(v___x_1222_, 1, v_a_1192_);
return v___x_1222_;
}
else
{
lean_object* v___x_1223_; lean_object* v___x_1224_; uint8_t v___x_1225_; 
v___x_1223_ = l_Lean_Syntax_getArg(v___x_1218_, v___x_1197_);
v___x_1224_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_1225_ = l_Lean_Syntax_matchesIdent(v___x_1223_, v___x_1224_);
lean_dec(v___x_1223_);
if (v___x_1225_ == 0)
{
lean_object* v___x_1226_; lean_object* v___x_1227_; 
lean_dec(v___x_1218_);
lean_dec(v___x_1204_);
lean_dec(v___x_1198_);
v___x_1226_ = lean_box(0);
v___x_1227_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1227_, 0, v___x_1226_);
lean_ctor_set(v___x_1227_, 1, v_a_1192_);
return v___x_1227_;
}
else
{
lean_object* v___x_1228_; lean_object* v___x_1229_; uint8_t v___x_1230_; 
v___x_1228_ = l_Lean_Syntax_getArg(v___x_1218_, v___x_1203_);
v___x_1229_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_1230_ = l_Lean_Syntax_matchesIdent(v___x_1228_, v___x_1229_);
lean_dec(v___x_1228_);
if (v___x_1230_ == 0)
{
lean_object* v___x_1231_; lean_object* v___x_1232_; 
lean_dec(v___x_1218_);
lean_dec(v___x_1204_);
lean_dec(v___x_1198_);
v___x_1231_ = lean_box(0);
v___x_1232_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1232_, 0, v___x_1231_);
lean_ctor_set(v___x_1232_, 1, v_a_1192_);
return v___x_1232_;
}
else
{
lean_object* v___x_1233_; lean_object* v___x_1234_; lean_object* v___x_1235_; uint8_t v___x_1236_; 
v___x_1233_ = l_Lean_Syntax_getArg(v___x_1218_, v___x_1205_);
lean_dec(v___x_1218_);
v___x_1234_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_1235_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_1236_ = l_Lean_Syntax_matchesLit(v___x_1233_, v___x_1234_, v___x_1235_);
lean_dec(v___x_1233_);
if (v___x_1236_ == 0)
{
lean_object* v___x_1237_; lean_object* v___x_1238_; 
lean_dec(v___x_1204_);
lean_dec(v___x_1198_);
v___x_1237_ = lean_box(0);
v___x_1238_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1238_, 0, v___x_1237_);
lean_ctor_set(v___x_1238_, 1, v_a_1192_);
return v___x_1238_;
}
else
{
lean_object* v___x_1239_; uint8_t v___x_1240_; 
v___x_1239_ = l_Lean_Syntax_getArg(v___x_1204_, v___x_1203_);
lean_dec(v___x_1204_);
lean_inc(v___x_1239_);
v___x_1240_ = l_Lean_Syntax_isOfKind(v___x_1239_, v___x_1193_);
if (v___x_1240_ == 0)
{
lean_object* v___x_1241_; lean_object* v___x_1242_; 
lean_dec(v___x_1239_);
lean_dec(v___x_1198_);
v___x_1241_ = lean_box(0);
v___x_1242_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1242_, 0, v___x_1241_);
lean_ctor_set(v___x_1242_, 1, v_a_1192_);
return v___x_1242_;
}
else
{
lean_object* v___x_1243_; lean_object* v___x_1244_; uint8_t v___x_1245_; 
v___x_1243_ = l_Lean_Syntax_getArg(v___x_1239_, v___x_1197_);
v___x_1244_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
v___x_1245_ = l_Lean_Syntax_matchesIdent(v___x_1243_, v___x_1244_);
lean_dec(v___x_1243_);
if (v___x_1245_ == 0)
{
lean_object* v___x_1246_; lean_object* v___x_1247_; 
lean_dec(v___x_1239_);
lean_dec(v___x_1198_);
v___x_1246_ = lean_box(0);
v___x_1247_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1247_, 0, v___x_1246_);
lean_ctor_set(v___x_1247_, 1, v_a_1192_);
return v___x_1247_;
}
else
{
lean_object* v___x_1248_; lean_object* v___x_1249_; uint8_t v___x_1250_; 
v___x_1248_ = l_Lean_Syntax_getArg(v___x_1239_, v___x_1203_);
lean_dec(v___x_1239_);
v___x_1249_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_1248_);
v___x_1250_ = l_Lean_Syntax_matchesNull(v___x_1248_, v___x_1249_);
if (v___x_1250_ == 0)
{
lean_object* v___x_1251_; lean_object* v___x_1252_; 
lean_dec(v___x_1248_);
lean_dec(v___x_1198_);
v___x_1251_ = lean_box(0);
v___x_1252_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1252_, 0, v___x_1251_);
lean_ctor_set(v___x_1252_, 1, v_a_1192_);
return v___x_1252_;
}
else
{
lean_object* v___x_1253_; lean_object* v___x_1254_; uint8_t v___x_1255_; 
v___x_1253_ = l_Lean_Syntax_getArg(v___x_1248_, v___x_1197_);
v___x_1254_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
lean_inc(v___x_1253_);
v___x_1255_ = l_Lean_Syntax_isOfKind(v___x_1253_, v___x_1254_);
if (v___x_1255_ == 0)
{
lean_object* v___x_1256_; lean_object* v___x_1257_; 
lean_dec(v___x_1253_);
lean_dec(v___x_1248_);
lean_dec(v___x_1198_);
v___x_1256_ = lean_box(0);
v___x_1257_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1257_, 0, v___x_1256_);
lean_ctor_set(v___x_1257_, 1, v_a_1192_);
return v___x_1257_;
}
else
{
lean_object* v___x_1258_; lean_object* v___x_1259_; uint8_t v___x_1260_; 
v___x_1258_ = l_Lean_Syntax_getArg(v___x_1253_, v___x_1203_);
v___x_1259_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_1260_ = l_Lean_Syntax_matchesIdent(v___x_1258_, v___x_1259_);
lean_dec(v___x_1258_);
if (v___x_1260_ == 0)
{
lean_object* v___x_1261_; lean_object* v___x_1262_; 
lean_dec(v___x_1253_);
lean_dec(v___x_1248_);
lean_dec(v___x_1198_);
v___x_1261_ = lean_box(0);
v___x_1262_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1262_, 0, v___x_1261_);
lean_ctor_set(v___x_1262_, 1, v_a_1192_);
return v___x_1262_;
}
else
{
lean_object* v___x_1263_; uint8_t v___x_1264_; 
v___x_1263_ = l_Lean_Syntax_getArg(v___x_1253_, v___x_1219_);
lean_dec(v___x_1253_);
v___x_1264_ = l_Lean_Syntax_matchesLit(v___x_1263_, v___x_1234_, v___x_1235_);
lean_dec(v___x_1263_);
if (v___x_1264_ == 0)
{
lean_object* v___x_1265_; lean_object* v___x_1266_; 
lean_dec(v___x_1248_);
lean_dec(v___x_1198_);
v___x_1265_ = lean_box(0);
v___x_1266_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1266_, 0, v___x_1265_);
lean_ctor_set(v___x_1266_, 1, v_a_1192_);
return v___x_1266_;
}
else
{
lean_object* v___x_1267_; lean_object* v___x_1268_; uint8_t v___x_1269_; 
v___x_1267_ = l_Lean_Syntax_getArg(v___x_1248_, v___x_1203_);
v___x_1268_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_1269_ = l_Lean_Syntax_matchesIdent(v___x_1267_, v___x_1268_);
lean_dec(v___x_1267_);
if (v___x_1269_ == 0)
{
lean_object* v___x_1270_; lean_object* v___x_1271_; 
lean_dec(v___x_1248_);
lean_dec(v___x_1198_);
v___x_1270_ = lean_box(0);
v___x_1271_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1271_, 0, v___x_1270_);
lean_ctor_set(v___x_1271_, 1, v_a_1192_);
return v___x_1271_;
}
else
{
lean_object* v___x_1272_; lean_object* v___x_1273_; uint8_t v___x_1274_; 
v___x_1272_ = l_Lean_Syntax_getArg(v___x_1248_, v___x_1205_);
v___x_1273_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_1274_ = l_Lean_Syntax_matchesIdent(v___x_1272_, v___x_1273_);
lean_dec(v___x_1272_);
if (v___x_1274_ == 0)
{
lean_object* v___x_1275_; lean_object* v___x_1276_; 
lean_dec(v___x_1248_);
lean_dec(v___x_1198_);
v___x_1275_ = lean_box(0);
v___x_1276_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1276_, 0, v___x_1275_);
lean_ctor_set(v___x_1276_, 1, v_a_1192_);
return v___x_1276_;
}
else
{
lean_object* v___x_1277_; uint8_t v___x_1278_; 
v___x_1277_ = l_Lean_Syntax_getArg(v___x_1248_, v___x_1219_);
lean_dec(v___x_1248_);
lean_inc(v___x_1277_);
v___x_1278_ = l_Lean_Syntax_isOfKind(v___x_1277_, v___x_1193_);
if (v___x_1278_ == 0)
{
lean_object* v___x_1279_; lean_object* v___x_1280_; 
lean_dec(v___x_1277_);
lean_dec(v___x_1198_);
v___x_1279_ = lean_box(0);
v___x_1280_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1280_, 0, v___x_1279_);
lean_ctor_set(v___x_1280_, 1, v_a_1192_);
return v___x_1280_;
}
else
{
lean_object* v___x_1281_; lean_object* v___x_1282_; uint8_t v___x_1283_; 
v___x_1281_ = l_Lean_Syntax_getArg(v___x_1277_, v___x_1197_);
v___x_1282_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_1283_ = l_Lean_Syntax_matchesIdent(v___x_1281_, v___x_1282_);
lean_dec(v___x_1281_);
if (v___x_1283_ == 0)
{
lean_object* v___x_1284_; lean_object* v___x_1285_; 
lean_dec(v___x_1277_);
lean_dec(v___x_1198_);
v___x_1284_ = lean_box(0);
v___x_1285_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1285_, 0, v___x_1284_);
lean_ctor_set(v___x_1285_, 1, v_a_1192_);
return v___x_1285_;
}
else
{
lean_object* v___x_1286_; uint8_t v___x_1287_; 
v___x_1286_ = l_Lean_Syntax_getArg(v___x_1277_, v___x_1203_);
lean_dec(v___x_1277_);
lean_inc(v___x_1286_);
v___x_1287_ = l_Lean_Syntax_matchesNull(v___x_1286_, v___x_1203_);
if (v___x_1287_ == 0)
{
lean_object* v___x_1288_; lean_object* v___x_1289_; 
lean_dec(v___x_1286_);
lean_dec(v___x_1198_);
v___x_1288_ = lean_box(0);
v___x_1289_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1289_, 0, v___x_1288_);
lean_ctor_set(v___x_1289_, 1, v_a_1192_);
return v___x_1289_;
}
else
{
lean_object* v___x_1290_; lean_object* v___x_1291_; uint8_t v___x_1292_; 
v___x_1290_ = l_Lean_Syntax_getArg(v___x_1286_, v___x_1197_);
lean_dec(v___x_1286_);
v___x_1291_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_1292_ = l_Lean_Syntax_matchesIdent(v___x_1290_, v___x_1291_);
lean_dec(v___x_1290_);
if (v___x_1292_ == 0)
{
lean_object* v___x_1293_; lean_object* v___x_1294_; 
lean_dec(v___x_1198_);
v___x_1293_ = lean_box(0);
v___x_1294_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1294_, 0, v___x_1293_);
lean_ctor_set(v___x_1294_, 1, v_a_1192_);
return v___x_1294_;
}
else
{
lean_object* v_ref_1295_; uint8_t v___x_1296_; lean_object* v___x_1297_; lean_object* v___x_1298_; lean_object* v___x_1299_; lean_object* v___x_1300_; lean_object* v___x_1301_; lean_object* v___x_1302_; 
v_ref_1295_ = l_Lean_replaceRef(v___x_1198_, v_a_1191_);
lean_dec(v___x_1198_);
v___x_1296_ = 0;
v___x_1297_ = l_Lean_SourceInfo_fromRef(v_ref_1295_, v___x_1296_);
lean_dec(v_ref_1295_);
v___x_1298_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__1));
v___x_1299_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_term_u03b3___closed__2));
lean_inc(v___x_1297_);
v___x_1300_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1300_, 0, v___x_1297_);
lean_ctor_set(v___x_1300_, 1, v___x_1299_);
v___x_1301_ = l_Lean_Syntax_node1(v___x_1297_, v___x_1298_, v___x_1300_);
v___x_1302_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1302_, 0, v___x_1301_);
lean_ctor_set(v___x_1302_, 1, v_a_1192_);
return v___x_1302_;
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
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__gauss__1___boxed(lean_object* v_x_1303_, lean_object* v_a_1304_, lean_object* v_a_1305_){
_start:
{
lean_object* v_res_1306_; 
v_res_1306_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__gauss__1(v_x_1303_, v_a_1304_, v_a_1305_);
lean_dec(v_a_1304_);
return v_res_1306_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__1(void){
_start:
{
lean_object* v___x_1320_; lean_object* v___x_1321_; 
v___x_1320_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__0));
v___x_1321_ = l_String_toRawSubstring_x27(v___x_1320_);
return v___x_1321_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1(lean_object* v_x_1336_, lean_object* v_a_1337_, lean_object* v_a_1338_){
_start:
{
lean_object* v___x_1339_; lean_object* v___x_1340_; uint8_t v___x_1341_; 
v___x_1339_ = lean_box(0);
v___x_1340_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__1));
v___x_1341_ = l_Lean_Syntax_isOfKind(v_x_1336_, v___x_1340_);
if (v___x_1341_ == 0)
{
lean_object* v___x_1342_; lean_object* v___x_1343_; 
v___x_1342_ = lean_box(1);
v___x_1343_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1343_, 0, v___x_1342_);
lean_ctor_set(v___x_1343_, 1, v_a_1338_);
return v___x_1343_;
}
else
{
lean_object* v_quotContext_1344_; lean_object* v_currMacroScope_1345_; lean_object* v_ref_1346_; uint8_t v___x_1347_; lean_object* v___x_1348_; lean_object* v___x_1349_; lean_object* v___x_1350_; lean_object* v___x_1351_; lean_object* v___x_1352_; lean_object* v___x_1353_; lean_object* v___x_1354_; lean_object* v___x_1355_; lean_object* v___x_1356_; lean_object* v___x_1357_; lean_object* v___x_1358_; lean_object* v___x_1359_; lean_object* v___x_1360_; lean_object* v___x_1361_; lean_object* v___x_1362_; lean_object* v___x_1363_; lean_object* v___x_1364_; lean_object* v___x_1365_; lean_object* v___x_1366_; lean_object* v___x_1367_; lean_object* v___x_1368_; lean_object* v___x_1369_; lean_object* v___x_1370_; lean_object* v___x_1371_; lean_object* v___x_1372_; lean_object* v___x_1373_; lean_object* v___x_1374_; lean_object* v___x_1375_; lean_object* v___x_1376_; lean_object* v___x_1377_; lean_object* v___x_1378_; lean_object* v___x_1379_; lean_object* v___x_1380_; lean_object* v___x_1381_; lean_object* v___x_1382_; lean_object* v___x_1383_; lean_object* v___x_1384_; lean_object* v___x_1385_; lean_object* v___x_1386_; lean_object* v___x_1387_; lean_object* v___x_1388_; lean_object* v___x_1389_; lean_object* v___x_1390_; lean_object* v___x_1391_; lean_object* v___x_1392_; lean_object* v___x_1393_; lean_object* v___x_1394_; lean_object* v___x_1395_; lean_object* v___x_1396_; lean_object* v___x_1397_; lean_object* v___x_1398_; lean_object* v___x_1399_; lean_object* v___x_1400_; lean_object* v___x_1401_; lean_object* v___x_1402_; lean_object* v___x_1403_; lean_object* v___x_1404_; lean_object* v___x_1405_; lean_object* v___x_1406_; lean_object* v___x_1407_; lean_object* v___x_1408_; lean_object* v___x_1409_; lean_object* v___x_1410_; lean_object* v___x_1411_; lean_object* v___x_1412_; lean_object* v___x_1413_; lean_object* v___x_1414_; lean_object* v___x_1415_; lean_object* v___x_1416_; lean_object* v___x_1417_; lean_object* v___x_1418_; lean_object* v___x_1419_; lean_object* v___x_1420_; lean_object* v___x_1421_; lean_object* v___x_1422_; lean_object* v___x_1423_; lean_object* v___x_1424_; lean_object* v___x_1425_; lean_object* v___x_1426_; lean_object* v___x_1427_; lean_object* v___x_1428_; lean_object* v___x_1429_; lean_object* v___x_1430_; lean_object* v___x_1431_; lean_object* v___x_1432_; lean_object* v___x_1433_; 
v_quotContext_1344_ = lean_ctor_get(v_a_1337_, 1);
v_currMacroScope_1345_ = lean_ctor_get(v_a_1337_, 2);
v_ref_1346_ = lean_ctor_get(v_a_1337_, 5);
v___x_1347_ = 0;
v___x_1348_ = l_Lean_SourceInfo_fromRef(v_ref_1346_, v___x_1347_);
v___x_1349_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
v___x_1350_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__1);
v___x_1351_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__2));
lean_inc_n(v_currMacroScope_1345_, 11);
lean_inc_n(v_quotContext_1344_, 11);
v___x_1352_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1351_, v_currMacroScope_1345_);
v___x_1353_ = lean_box(0);
v___x_1354_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___closed__5));
lean_inc_n(v___x_1348_, 29);
v___x_1355_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1355_, 0, v___x_1348_);
lean_ctor_set(v___x_1355_, 1, v___x_1350_);
lean_ctor_set(v___x_1355_, 2, v___x_1352_);
lean_ctor_set(v___x_1355_, 3, v___x_1354_);
v___x_1356_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12));
v___x_1357_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45));
v___x_1358_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47));
v___x_1359_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8));
v___x_1360_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1360_, 0, v___x_1348_);
lean_ctor_set(v___x_1360_, 1, v___x_1359_);
v___x_1361_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49));
v___x_1362_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51);
v___x_1363_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1339_, v_currMacroScope_1345_);
v___x_1364_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__67));
v___x_1365_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1365_, 0, v___x_1348_);
lean_ctor_set(v___x_1365_, 1, v___x_1362_);
lean_ctor_set(v___x_1365_, 2, v___x_1363_);
lean_ctor_set(v___x_1365_, 3, v___x_1364_);
v___x_1366_ = l_Lean_Syntax_node1(v___x_1348_, v___x_1361_, v___x_1365_);
lean_inc_ref(v___x_1360_);
v___x_1367_ = l_Lean_Syntax_node2(v___x_1348_, v___x_1358_, v___x_1360_, v___x_1366_);
v___x_1368_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6);
v___x_1369_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_1370_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1369_, v_currMacroScope_1345_);
v___x_1371_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__10));
v___x_1372_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1372_, 0, v___x_1348_);
lean_ctor_set(v___x_1372_, 1, v___x_1368_);
lean_ctor_set(v___x_1372_, 2, v___x_1370_);
lean_ctor_set(v___x_1372_, 3, v___x_1371_);
v___x_1373_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14);
v___x_1374_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_1375_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1374_, v_currMacroScope_1345_);
v___x_1376_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__30));
v___x_1377_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1377_, 0, v___x_1348_);
lean_ctor_set(v___x_1377_, 1, v___x_1373_);
lean_ctor_set(v___x_1377_, 2, v___x_1375_);
lean_ctor_set(v___x_1377_, 3, v___x_1376_);
v___x_1378_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32);
v___x_1379_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_1380_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1379_, v_currMacroScope_1345_);
v___x_1381_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__45));
v___x_1382_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1382_, 0, v___x_1348_);
lean_ctor_set(v___x_1382_, 1, v___x_1378_);
lean_ctor_set(v___x_1382_, 2, v___x_1380_);
lean_ctor_set(v___x_1382_, 3, v___x_1381_);
v___x_1383_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_1384_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_1385_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1385_, 0, v___x_1348_);
lean_ctor_set(v___x_1385_, 1, v___x_1384_);
v___x_1386_ = l_Lean_Syntax_node1(v___x_1348_, v___x_1383_, v___x_1385_);
lean_inc(v___x_1386_);
v___x_1387_ = l_Lean_Syntax_node3(v___x_1348_, v___x_1356_, v___x_1377_, v___x_1382_, v___x_1386_);
v___x_1388_ = l_Lean_Syntax_node2(v___x_1348_, v___x_1349_, v___x_1372_, v___x_1387_);
v___x_1389_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13));
v___x_1390_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1390_, 0, v___x_1348_);
lean_ctor_set(v___x_1390_, 1, v___x_1389_);
lean_inc_ref_n(v___x_1390_, 3);
lean_inc_n(v___x_1367_, 2);
v___x_1391_ = l_Lean_Syntax_node3(v___x_1348_, v___x_1357_, v___x_1367_, v___x_1388_, v___x_1390_);
v___x_1392_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1);
v___x_1393_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
v___x_1394_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1393_, v_currMacroScope_1345_);
v___x_1395_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__5));
v___x_1396_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1396_, 0, v___x_1348_);
lean_ctor_set(v___x_1396_, 1, v___x_1392_);
lean_ctor_set(v___x_1396_, 2, v___x_1394_);
lean_ctor_set(v___x_1396_, 3, v___x_1395_);
v___x_1397_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
v___x_1398_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10);
v___x_1399_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_1400_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1399_, v_currMacroScope_1345_);
v___x_1401_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1401_, 0, v___x_1348_);
lean_ctor_set(v___x_1401_, 1, v___x_1398_);
lean_ctor_set(v___x_1401_, 2, v___x_1400_);
lean_ctor_set(v___x_1401_, 3, v___x_1353_);
v___x_1402_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__12));
v___x_1403_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1403_, 0, v___x_1348_);
lean_ctor_set(v___x_1403_, 1, v___x_1402_);
v___x_1404_ = l_Lean_Syntax_node5(v___x_1348_, v___x_1397_, v___x_1360_, v___x_1401_, v___x_1403_, v___x_1386_, v___x_1390_);
v___x_1405_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15);
v___x_1406_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_1407_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1406_, v_currMacroScope_1345_);
v___x_1408_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__28));
v___x_1409_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1409_, 0, v___x_1348_);
lean_ctor_set(v___x_1409_, 1, v___x_1405_);
lean_ctor_set(v___x_1409_, 2, v___x_1407_);
lean_ctor_set(v___x_1409_, 3, v___x_1408_);
v___x_1410_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30);
v___x_1411_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_1412_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1411_, v_currMacroScope_1345_);
v___x_1413_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__43));
v___x_1414_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1414_, 0, v___x_1348_);
lean_ctor_set(v___x_1414_, 1, v___x_1410_);
lean_ctor_set(v___x_1414_, 2, v___x_1412_);
lean_ctor_set(v___x_1414_, 3, v___x_1413_);
v___x_1415_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69);
v___x_1416_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_1417_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1416_, v_currMacroScope_1345_);
v___x_1418_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__75));
v___x_1419_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1419_, 0, v___x_1348_);
lean_ctor_set(v___x_1419_, 1, v___x_1415_);
lean_ctor_set(v___x_1419_, 2, v___x_1417_);
lean_ctor_set(v___x_1419_, 3, v___x_1418_);
v___x_1420_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77);
v___x_1421_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_1422_ = l_Lean_addMacroScope(v_quotContext_1344_, v___x_1421_, v_currMacroScope_1345_);
v___x_1423_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__90));
v___x_1424_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1424_, 0, v___x_1348_);
lean_ctor_set(v___x_1424_, 1, v___x_1420_);
lean_ctor_set(v___x_1424_, 2, v___x_1422_);
lean_ctor_set(v___x_1424_, 3, v___x_1423_);
v___x_1425_ = l_Lean_Syntax_node1(v___x_1348_, v___x_1356_, v___x_1424_);
v___x_1426_ = l_Lean_Syntax_node2(v___x_1348_, v___x_1349_, v___x_1419_, v___x_1425_);
v___x_1427_ = l_Lean_Syntax_node3(v___x_1348_, v___x_1357_, v___x_1367_, v___x_1426_, v___x_1390_);
v___x_1428_ = l_Lean_Syntax_node4(v___x_1348_, v___x_1356_, v___x_1404_, v___x_1409_, v___x_1414_, v___x_1427_);
v___x_1429_ = l_Lean_Syntax_node2(v___x_1348_, v___x_1349_, v___x_1396_, v___x_1428_);
v___x_1430_ = l_Lean_Syntax_node3(v___x_1348_, v___x_1357_, v___x_1367_, v___x_1429_, v___x_1390_);
v___x_1431_ = l_Lean_Syntax_node2(v___x_1348_, v___x_1356_, v___x_1391_, v___x_1430_);
v___x_1432_ = l_Lean_Syntax_node2(v___x_1348_, v___x_1349_, v___x_1355_, v___x_1431_);
v___x_1433_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1433_, 0, v___x_1432_);
lean_ctor_set(v___x_1433_, 1, v_a_1338_);
return v___x_1433_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1___boxed(lean_object* v_x_1434_, lean_object* v_a_1435_, lean_object* v_a_1436_){
_start:
{
lean_object* v_res_1437_; 
v_res_1437_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termGamN__1(v_x_1434_, v_a_1435_, v_a_1436_);
lean_dec_ref(v_a_1435_);
return v_res_1437_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__GamA__1(lean_object* v_x_1438_, lean_object* v_a_1439_, lean_object* v_a_1440_){
_start:
{
lean_object* v___x_1441_; uint8_t v___x_1442_; 
v___x_1441_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
lean_inc(v_x_1438_);
v___x_1442_ = l_Lean_Syntax_isOfKind(v_x_1438_, v___x_1441_);
if (v___x_1442_ == 0)
{
lean_object* v___x_1443_; lean_object* v___x_1444_; 
lean_dec(v_x_1438_);
v___x_1443_ = lean_box(0);
v___x_1444_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1444_, 0, v___x_1443_);
lean_ctor_set(v___x_1444_, 1, v_a_1440_);
return v___x_1444_;
}
else
{
lean_object* v___x_1445_; lean_object* v___x_1446_; lean_object* v___x_1447_; uint8_t v___x_1448_; 
v___x_1445_ = lean_unsigned_to_nat(0u);
v___x_1446_ = l_Lean_Syntax_getArg(v_x_1438_, v___x_1445_);
v___x_1447_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1));
lean_inc(v___x_1446_);
v___x_1448_ = l_Lean_Syntax_isOfKind(v___x_1446_, v___x_1447_);
if (v___x_1448_ == 0)
{
lean_object* v___x_1449_; lean_object* v___x_1450_; 
lean_dec(v___x_1446_);
lean_dec(v_x_1438_);
v___x_1449_ = lean_box(0);
v___x_1450_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1450_, 0, v___x_1449_);
lean_ctor_set(v___x_1450_, 1, v_a_1440_);
return v___x_1450_;
}
else
{
lean_object* v___x_1451_; lean_object* v___x_1452_; lean_object* v___x_1453_; uint8_t v___x_1454_; 
v___x_1451_ = lean_unsigned_to_nat(1u);
v___x_1452_ = l_Lean_Syntax_getArg(v_x_1438_, v___x_1451_);
lean_dec(v_x_1438_);
v___x_1453_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_1452_);
v___x_1454_ = l_Lean_Syntax_matchesNull(v___x_1452_, v___x_1453_);
if (v___x_1454_ == 0)
{
lean_object* v___x_1455_; lean_object* v___x_1456_; 
lean_dec(v___x_1452_);
lean_dec(v___x_1446_);
v___x_1455_ = lean_box(0);
v___x_1456_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1456_, 0, v___x_1455_);
lean_ctor_set(v___x_1456_, 1, v_a_1440_);
return v___x_1456_;
}
else
{
lean_object* v___x_1457_; uint8_t v___x_1458_; 
v___x_1457_ = l_Lean_Syntax_getArg(v___x_1452_, v___x_1445_);
lean_inc(v___x_1457_);
v___x_1458_ = l_Lean_Syntax_isOfKind(v___x_1457_, v___x_1441_);
if (v___x_1458_ == 0)
{
lean_object* v___x_1459_; lean_object* v___x_1460_; 
lean_dec(v___x_1457_);
lean_dec(v___x_1452_);
lean_dec(v___x_1446_);
v___x_1459_ = lean_box(0);
v___x_1460_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1460_, 0, v___x_1459_);
lean_ctor_set(v___x_1460_, 1, v_a_1440_);
return v___x_1460_;
}
else
{
lean_object* v___x_1461_; lean_object* v___x_1462_; uint8_t v___x_1463_; 
v___x_1461_ = l_Lean_Syntax_getArg(v___x_1457_, v___x_1445_);
v___x_1462_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_1463_ = l_Lean_Syntax_matchesIdent(v___x_1461_, v___x_1462_);
lean_dec(v___x_1461_);
if (v___x_1463_ == 0)
{
lean_object* v___x_1464_; lean_object* v___x_1465_; 
lean_dec(v___x_1457_);
lean_dec(v___x_1452_);
lean_dec(v___x_1446_);
v___x_1464_ = lean_box(0);
v___x_1465_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1465_, 0, v___x_1464_);
lean_ctor_set(v___x_1465_, 1, v_a_1440_);
return v___x_1465_;
}
else
{
lean_object* v___x_1466_; lean_object* v___x_1467_; uint8_t v___x_1468_; 
v___x_1466_ = l_Lean_Syntax_getArg(v___x_1457_, v___x_1451_);
lean_dec(v___x_1457_);
v___x_1467_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_1466_);
v___x_1468_ = l_Lean_Syntax_matchesNull(v___x_1466_, v___x_1467_);
if (v___x_1468_ == 0)
{
lean_object* v___x_1469_; lean_object* v___x_1470_; 
lean_dec(v___x_1466_);
lean_dec(v___x_1452_);
lean_dec(v___x_1446_);
v___x_1469_ = lean_box(0);
v___x_1470_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1470_, 0, v___x_1469_);
lean_ctor_set(v___x_1470_, 1, v_a_1440_);
return v___x_1470_;
}
else
{
lean_object* v___x_1471_; lean_object* v___x_1472_; uint8_t v___x_1473_; 
v___x_1471_ = l_Lean_Syntax_getArg(v___x_1466_, v___x_1445_);
v___x_1472_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_1473_ = l_Lean_Syntax_matchesIdent(v___x_1471_, v___x_1472_);
lean_dec(v___x_1471_);
if (v___x_1473_ == 0)
{
lean_object* v___x_1474_; lean_object* v___x_1475_; 
lean_dec(v___x_1466_);
lean_dec(v___x_1452_);
lean_dec(v___x_1446_);
v___x_1474_ = lean_box(0);
v___x_1475_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1475_, 0, v___x_1474_);
lean_ctor_set(v___x_1475_, 1, v_a_1440_);
return v___x_1475_;
}
else
{
lean_object* v___x_1476_; lean_object* v___x_1477_; uint8_t v___x_1478_; 
v___x_1476_ = l_Lean_Syntax_getArg(v___x_1466_, v___x_1451_);
v___x_1477_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_1478_ = l_Lean_Syntax_matchesIdent(v___x_1476_, v___x_1477_);
lean_dec(v___x_1476_);
if (v___x_1478_ == 0)
{
lean_object* v___x_1479_; lean_object* v___x_1480_; 
lean_dec(v___x_1466_);
lean_dec(v___x_1452_);
lean_dec(v___x_1446_);
v___x_1479_ = lean_box(0);
v___x_1480_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1480_, 0, v___x_1479_);
lean_ctor_set(v___x_1480_, 1, v_a_1440_);
return v___x_1480_;
}
else
{
lean_object* v___x_1481_; lean_object* v___x_1482_; lean_object* v___x_1483_; uint8_t v___x_1484_; 
v___x_1481_ = l_Lean_Syntax_getArg(v___x_1466_, v___x_1453_);
lean_dec(v___x_1466_);
v___x_1482_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_1483_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_1484_ = l_Lean_Syntax_matchesLit(v___x_1481_, v___x_1482_, v___x_1483_);
lean_dec(v___x_1481_);
if (v___x_1484_ == 0)
{
lean_object* v___x_1485_; lean_object* v___x_1486_; 
lean_dec(v___x_1452_);
lean_dec(v___x_1446_);
v___x_1485_ = lean_box(0);
v___x_1486_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1486_, 0, v___x_1485_);
lean_ctor_set(v___x_1486_, 1, v_a_1440_);
return v___x_1486_;
}
else
{
lean_object* v___x_1487_; uint8_t v___x_1488_; 
v___x_1487_ = l_Lean_Syntax_getArg(v___x_1452_, v___x_1451_);
lean_dec(v___x_1452_);
lean_inc(v___x_1487_);
v___x_1488_ = l_Lean_Syntax_isOfKind(v___x_1487_, v___x_1441_);
if (v___x_1488_ == 0)
{
lean_object* v___x_1489_; lean_object* v___x_1490_; 
lean_dec(v___x_1487_);
lean_dec(v___x_1446_);
v___x_1489_ = lean_box(0);
v___x_1490_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1490_, 0, v___x_1489_);
lean_ctor_set(v___x_1490_, 1, v_a_1440_);
return v___x_1490_;
}
else
{
lean_object* v___x_1491_; lean_object* v___x_1492_; uint8_t v___x_1493_; 
v___x_1491_ = l_Lean_Syntax_getArg(v___x_1487_, v___x_1445_);
v___x_1492_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
v___x_1493_ = l_Lean_Syntax_matchesIdent(v___x_1491_, v___x_1492_);
lean_dec(v___x_1491_);
if (v___x_1493_ == 0)
{
lean_object* v___x_1494_; lean_object* v___x_1495_; 
lean_dec(v___x_1487_);
lean_dec(v___x_1446_);
v___x_1494_ = lean_box(0);
v___x_1495_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1495_, 0, v___x_1494_);
lean_ctor_set(v___x_1495_, 1, v_a_1440_);
return v___x_1495_;
}
else
{
lean_object* v___x_1496_; lean_object* v___x_1497_; uint8_t v___x_1498_; 
v___x_1496_ = l_Lean_Syntax_getArg(v___x_1487_, v___x_1451_);
lean_dec(v___x_1487_);
v___x_1497_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_1496_);
v___x_1498_ = l_Lean_Syntax_matchesNull(v___x_1496_, v___x_1497_);
if (v___x_1498_ == 0)
{
lean_object* v___x_1499_; lean_object* v___x_1500_; 
lean_dec(v___x_1496_);
lean_dec(v___x_1446_);
v___x_1499_ = lean_box(0);
v___x_1500_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1500_, 0, v___x_1499_);
lean_ctor_set(v___x_1500_, 1, v_a_1440_);
return v___x_1500_;
}
else
{
lean_object* v___x_1501_; lean_object* v___x_1502_; uint8_t v___x_1503_; 
v___x_1501_ = l_Lean_Syntax_getArg(v___x_1496_, v___x_1445_);
v___x_1502_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
lean_inc(v___x_1501_);
v___x_1503_ = l_Lean_Syntax_isOfKind(v___x_1501_, v___x_1502_);
if (v___x_1503_ == 0)
{
lean_object* v___x_1504_; lean_object* v___x_1505_; 
lean_dec(v___x_1501_);
lean_dec(v___x_1496_);
lean_dec(v___x_1446_);
v___x_1504_ = lean_box(0);
v___x_1505_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1505_, 0, v___x_1504_);
lean_ctor_set(v___x_1505_, 1, v_a_1440_);
return v___x_1505_;
}
else
{
lean_object* v___x_1506_; lean_object* v___x_1507_; uint8_t v___x_1508_; 
v___x_1506_ = l_Lean_Syntax_getArg(v___x_1501_, v___x_1451_);
v___x_1507_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_1508_ = l_Lean_Syntax_matchesIdent(v___x_1506_, v___x_1507_);
lean_dec(v___x_1506_);
if (v___x_1508_ == 0)
{
lean_object* v___x_1509_; lean_object* v___x_1510_; 
lean_dec(v___x_1501_);
lean_dec(v___x_1496_);
lean_dec(v___x_1446_);
v___x_1509_ = lean_box(0);
v___x_1510_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1510_, 0, v___x_1509_);
lean_ctor_set(v___x_1510_, 1, v_a_1440_);
return v___x_1510_;
}
else
{
lean_object* v___x_1511_; uint8_t v___x_1512_; 
v___x_1511_ = l_Lean_Syntax_getArg(v___x_1501_, v___x_1467_);
lean_dec(v___x_1501_);
v___x_1512_ = l_Lean_Syntax_matchesLit(v___x_1511_, v___x_1482_, v___x_1483_);
lean_dec(v___x_1511_);
if (v___x_1512_ == 0)
{
lean_object* v___x_1513_; lean_object* v___x_1514_; 
lean_dec(v___x_1496_);
lean_dec(v___x_1446_);
v___x_1513_ = lean_box(0);
v___x_1514_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1514_, 0, v___x_1513_);
lean_ctor_set(v___x_1514_, 1, v_a_1440_);
return v___x_1514_;
}
else
{
lean_object* v___x_1515_; lean_object* v___x_1516_; uint8_t v___x_1517_; 
v___x_1515_ = l_Lean_Syntax_getArg(v___x_1496_, v___x_1451_);
v___x_1516_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_1517_ = l_Lean_Syntax_matchesIdent(v___x_1515_, v___x_1516_);
lean_dec(v___x_1515_);
if (v___x_1517_ == 0)
{
lean_object* v___x_1518_; lean_object* v___x_1519_; 
lean_dec(v___x_1496_);
lean_dec(v___x_1446_);
v___x_1518_ = lean_box(0);
v___x_1519_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1519_, 0, v___x_1518_);
lean_ctor_set(v___x_1519_, 1, v_a_1440_);
return v___x_1519_;
}
else
{
lean_object* v___x_1520_; lean_object* v___x_1521_; uint8_t v___x_1522_; 
v___x_1520_ = l_Lean_Syntax_getArg(v___x_1496_, v___x_1453_);
v___x_1521_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_1522_ = l_Lean_Syntax_matchesIdent(v___x_1520_, v___x_1521_);
lean_dec(v___x_1520_);
if (v___x_1522_ == 0)
{
lean_object* v___x_1523_; lean_object* v___x_1524_; 
lean_dec(v___x_1496_);
lean_dec(v___x_1446_);
v___x_1523_ = lean_box(0);
v___x_1524_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1524_, 0, v___x_1523_);
lean_ctor_set(v___x_1524_, 1, v_a_1440_);
return v___x_1524_;
}
else
{
lean_object* v___x_1525_; uint8_t v___x_1526_; 
v___x_1525_ = l_Lean_Syntax_getArg(v___x_1496_, v___x_1467_);
lean_dec(v___x_1496_);
lean_inc(v___x_1525_);
v___x_1526_ = l_Lean_Syntax_isOfKind(v___x_1525_, v___x_1441_);
if (v___x_1526_ == 0)
{
lean_object* v___x_1527_; lean_object* v___x_1528_; 
lean_dec(v___x_1525_);
lean_dec(v___x_1446_);
v___x_1527_ = lean_box(0);
v___x_1528_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1528_, 0, v___x_1527_);
lean_ctor_set(v___x_1528_, 1, v_a_1440_);
return v___x_1528_;
}
else
{
lean_object* v___x_1529_; lean_object* v___x_1530_; uint8_t v___x_1531_; 
v___x_1529_ = l_Lean_Syntax_getArg(v___x_1525_, v___x_1445_);
v___x_1530_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_1531_ = l_Lean_Syntax_matchesIdent(v___x_1529_, v___x_1530_);
lean_dec(v___x_1529_);
if (v___x_1531_ == 0)
{
lean_object* v___x_1532_; lean_object* v___x_1533_; 
lean_dec(v___x_1525_);
lean_dec(v___x_1446_);
v___x_1532_ = lean_box(0);
v___x_1533_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1533_, 0, v___x_1532_);
lean_ctor_set(v___x_1533_, 1, v_a_1440_);
return v___x_1533_;
}
else
{
lean_object* v___x_1534_; uint8_t v___x_1535_; 
v___x_1534_ = l_Lean_Syntax_getArg(v___x_1525_, v___x_1451_);
lean_dec(v___x_1525_);
lean_inc(v___x_1534_);
v___x_1535_ = l_Lean_Syntax_matchesNull(v___x_1534_, v___x_1451_);
if (v___x_1535_ == 0)
{
lean_object* v___x_1536_; lean_object* v___x_1537_; 
lean_dec(v___x_1534_);
lean_dec(v___x_1446_);
v___x_1536_ = lean_box(0);
v___x_1537_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1537_, 0, v___x_1536_);
lean_ctor_set(v___x_1537_, 1, v_a_1440_);
return v___x_1537_;
}
else
{
lean_object* v___x_1538_; lean_object* v___x_1539_; uint8_t v___x_1540_; 
v___x_1538_ = l_Lean_Syntax_getArg(v___x_1534_, v___x_1445_);
lean_dec(v___x_1534_);
v___x_1539_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_1540_ = l_Lean_Syntax_matchesIdent(v___x_1538_, v___x_1539_);
lean_dec(v___x_1538_);
if (v___x_1540_ == 0)
{
lean_object* v___x_1541_; lean_object* v___x_1542_; 
lean_dec(v___x_1446_);
v___x_1541_ = lean_box(0);
v___x_1542_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1542_, 0, v___x_1541_);
lean_ctor_set(v___x_1542_, 1, v_a_1440_);
return v___x_1542_;
}
else
{
lean_object* v_ref_1543_; uint8_t v___x_1544_; lean_object* v___x_1545_; lean_object* v___x_1546_; lean_object* v___x_1547_; lean_object* v___x_1548_; lean_object* v___x_1549_; lean_object* v___x_1550_; 
v_ref_1543_ = l_Lean_replaceRef(v___x_1446_, v_a_1439_);
lean_dec(v___x_1446_);
v___x_1544_ = 0;
v___x_1545_ = l_Lean_SourceInfo_fromRef(v_ref_1543_, v___x_1544_);
lean_dec(v_ref_1543_);
v___x_1546_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__1));
v___x_1547_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termGamN___closed__2));
lean_inc(v___x_1545_);
v___x_1548_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1548_, 0, v___x_1545_);
lean_ctor_set(v___x_1548_, 1, v___x_1547_);
v___x_1549_ = l_Lean_Syntax_node1(v___x_1545_, v___x_1546_, v___x_1548_);
v___x_1550_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1550_, 0, v___x_1549_);
lean_ctor_set(v___x_1550_, 1, v_a_1440_);
return v___x_1550_;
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
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__GamA__1___boxed(lean_object* v_x_1551_, lean_object* v_a_1552_, lean_object* v_a_1553_){
_start:
{
lean_object* v_res_1554_; 
v_res_1554_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__Gm__GamA__1(v_x_1551_, v_a_1552_, v_a_1553_);
lean_dec(v_a_1552_);
return v_res_1554_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__1(void){
_start:
{
lean_object* v___x_1568_; lean_object* v___x_1569_; 
v___x_1568_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__0));
v___x_1569_ = l_String_toRawSubstring_x27(v___x_1568_);
return v___x_1569_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1(lean_object* v_x_1584_, lean_object* v_a_1585_, lean_object* v_a_1586_){
_start:
{
lean_object* v___x_1587_; lean_object* v___x_1588_; uint8_t v___x_1589_; 
v___x_1587_ = lean_box(0);
v___x_1588_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__1));
v___x_1589_ = l_Lean_Syntax_isOfKind(v_x_1584_, v___x_1588_);
if (v___x_1589_ == 0)
{
lean_object* v___x_1590_; lean_object* v___x_1591_; 
v___x_1590_ = lean_box(1);
v___x_1591_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1591_, 0, v___x_1590_);
lean_ctor_set(v___x_1591_, 1, v_a_1586_);
return v___x_1591_;
}
else
{
lean_object* v_quotContext_1592_; lean_object* v_currMacroScope_1593_; lean_object* v_ref_1594_; uint8_t v___x_1595_; lean_object* v___x_1596_; lean_object* v___x_1597_; lean_object* v___x_1598_; lean_object* v___x_1599_; lean_object* v___x_1600_; lean_object* v___x_1601_; lean_object* v___x_1602_; lean_object* v___x_1603_; lean_object* v___x_1604_; lean_object* v___x_1605_; lean_object* v___x_1606_; lean_object* v___x_1607_; lean_object* v___x_1608_; lean_object* v___x_1609_; lean_object* v___x_1610_; lean_object* v___x_1611_; lean_object* v___x_1612_; lean_object* v___x_1613_; lean_object* v___x_1614_; lean_object* v___x_1615_; lean_object* v___x_1616_; lean_object* v___x_1617_; lean_object* v___x_1618_; lean_object* v___x_1619_; lean_object* v___x_1620_; lean_object* v___x_1621_; lean_object* v___x_1622_; lean_object* v___x_1623_; lean_object* v___x_1624_; lean_object* v___x_1625_; lean_object* v___x_1626_; lean_object* v___x_1627_; lean_object* v___x_1628_; lean_object* v___x_1629_; lean_object* v___x_1630_; lean_object* v___x_1631_; lean_object* v___x_1632_; lean_object* v___x_1633_; lean_object* v___x_1634_; lean_object* v___x_1635_; lean_object* v___x_1636_; lean_object* v___x_1637_; lean_object* v___x_1638_; lean_object* v___x_1639_; lean_object* v___x_1640_; lean_object* v___x_1641_; lean_object* v___x_1642_; lean_object* v___x_1643_; lean_object* v___x_1644_; lean_object* v___x_1645_; lean_object* v___x_1646_; lean_object* v___x_1647_; lean_object* v___x_1648_; lean_object* v___x_1649_; lean_object* v___x_1650_; lean_object* v___x_1651_; lean_object* v___x_1652_; lean_object* v___x_1653_; lean_object* v___x_1654_; lean_object* v___x_1655_; lean_object* v___x_1656_; lean_object* v___x_1657_; lean_object* v___x_1658_; lean_object* v___x_1659_; lean_object* v___x_1660_; lean_object* v___x_1661_; lean_object* v___x_1662_; lean_object* v___x_1663_; lean_object* v___x_1664_; lean_object* v___x_1665_; lean_object* v___x_1666_; lean_object* v___x_1667_; lean_object* v___x_1668_; lean_object* v___x_1669_; lean_object* v___x_1670_; lean_object* v___x_1671_; lean_object* v___x_1672_; lean_object* v___x_1673_; lean_object* v___x_1674_; lean_object* v___x_1675_; lean_object* v___x_1676_; lean_object* v___x_1677_; lean_object* v___x_1678_; lean_object* v___x_1679_; lean_object* v___x_1680_; lean_object* v___x_1681_; 
v_quotContext_1592_ = lean_ctor_get(v_a_1585_, 1);
v_currMacroScope_1593_ = lean_ctor_get(v_a_1585_, 2);
v_ref_1594_ = lean_ctor_get(v_a_1585_, 5);
v___x_1595_ = 0;
v___x_1596_ = l_Lean_SourceInfo_fromRef(v_ref_1594_, v___x_1595_);
v___x_1597_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
v___x_1598_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__1);
v___x_1599_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__2));
lean_inc_n(v_currMacroScope_1593_, 11);
lean_inc_n(v_quotContext_1592_, 11);
v___x_1600_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1599_, v_currMacroScope_1593_);
v___x_1601_ = lean_box(0);
v___x_1602_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___closed__5));
lean_inc_n(v___x_1596_, 29);
v___x_1603_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1603_, 0, v___x_1596_);
lean_ctor_set(v___x_1603_, 1, v___x_1598_);
lean_ctor_set(v___x_1603_, 2, v___x_1600_);
lean_ctor_set(v___x_1603_, 3, v___x_1602_);
v___x_1604_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12));
v___x_1605_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45));
v___x_1606_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47));
v___x_1607_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8));
v___x_1608_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1608_, 0, v___x_1596_);
lean_ctor_set(v___x_1608_, 1, v___x_1607_);
v___x_1609_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49));
v___x_1610_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51);
v___x_1611_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1587_, v_currMacroScope_1593_);
v___x_1612_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__67));
v___x_1613_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1613_, 0, v___x_1596_);
lean_ctor_set(v___x_1613_, 1, v___x_1610_);
lean_ctor_set(v___x_1613_, 2, v___x_1611_);
lean_ctor_set(v___x_1613_, 3, v___x_1612_);
v___x_1614_ = l_Lean_Syntax_node1(v___x_1596_, v___x_1609_, v___x_1613_);
lean_inc_ref(v___x_1608_);
v___x_1615_ = l_Lean_Syntax_node2(v___x_1596_, v___x_1606_, v___x_1608_, v___x_1614_);
v___x_1616_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__6);
v___x_1617_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_1618_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1617_, v_currMacroScope_1593_);
v___x_1619_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__10));
v___x_1620_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1620_, 0, v___x_1596_);
lean_ctor_set(v___x_1620_, 1, v___x_1616_);
lean_ctor_set(v___x_1620_, 2, v___x_1618_);
lean_ctor_set(v___x_1620_, 3, v___x_1619_);
v___x_1621_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__14);
v___x_1622_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_1623_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1622_, v_currMacroScope_1593_);
v___x_1624_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__30));
v___x_1625_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1625_, 0, v___x_1596_);
lean_ctor_set(v___x_1625_, 1, v___x_1621_);
lean_ctor_set(v___x_1625_, 2, v___x_1623_);
lean_ctor_set(v___x_1625_, 3, v___x_1624_);
v___x_1626_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__32);
v___x_1627_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_1628_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1627_, v_currMacroScope_1593_);
v___x_1629_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__45));
v___x_1630_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1630_, 0, v___x_1596_);
lean_ctor_set(v___x_1630_, 1, v___x_1626_);
lean_ctor_set(v___x_1630_, 2, v___x_1628_);
lean_ctor_set(v___x_1630_, 3, v___x_1629_);
v___x_1631_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_1632_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_1633_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1633_, 0, v___x_1596_);
lean_ctor_set(v___x_1633_, 1, v___x_1632_);
v___x_1634_ = l_Lean_Syntax_node1(v___x_1596_, v___x_1631_, v___x_1633_);
lean_inc(v___x_1634_);
v___x_1635_ = l_Lean_Syntax_node3(v___x_1596_, v___x_1604_, v___x_1625_, v___x_1630_, v___x_1634_);
v___x_1636_ = l_Lean_Syntax_node2(v___x_1596_, v___x_1597_, v___x_1620_, v___x_1635_);
v___x_1637_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13));
v___x_1638_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1638_, 0, v___x_1596_);
lean_ctor_set(v___x_1638_, 1, v___x_1637_);
lean_inc_ref_n(v___x_1638_, 3);
lean_inc_n(v___x_1615_, 2);
v___x_1639_ = l_Lean_Syntax_node3(v___x_1596_, v___x_1605_, v___x_1615_, v___x_1636_, v___x_1638_);
v___x_1640_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1);
v___x_1641_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
v___x_1642_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1641_, v_currMacroScope_1593_);
v___x_1643_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__5));
v___x_1644_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1644_, 0, v___x_1596_);
lean_ctor_set(v___x_1644_, 1, v___x_1640_);
lean_ctor_set(v___x_1644_, 2, v___x_1642_);
lean_ctor_set(v___x_1644_, 3, v___x_1643_);
v___x_1645_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
v___x_1646_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10);
v___x_1647_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_1648_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1647_, v_currMacroScope_1593_);
v___x_1649_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1649_, 0, v___x_1596_);
lean_ctor_set(v___x_1649_, 1, v___x_1646_);
lean_ctor_set(v___x_1649_, 2, v___x_1648_);
lean_ctor_set(v___x_1649_, 3, v___x_1601_);
v___x_1650_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__12));
v___x_1651_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1651_, 0, v___x_1596_);
lean_ctor_set(v___x_1651_, 1, v___x_1650_);
v___x_1652_ = l_Lean_Syntax_node5(v___x_1596_, v___x_1645_, v___x_1608_, v___x_1649_, v___x_1651_, v___x_1634_, v___x_1638_);
v___x_1653_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15);
v___x_1654_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_1655_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1654_, v_currMacroScope_1593_);
v___x_1656_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__28));
v___x_1657_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1657_, 0, v___x_1596_);
lean_ctor_set(v___x_1657_, 1, v___x_1653_);
lean_ctor_set(v___x_1657_, 2, v___x_1655_);
lean_ctor_set(v___x_1657_, 3, v___x_1656_);
v___x_1658_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30);
v___x_1659_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_1660_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1659_, v_currMacroScope_1593_);
v___x_1661_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__43));
v___x_1662_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1662_, 0, v___x_1596_);
lean_ctor_set(v___x_1662_, 1, v___x_1658_);
lean_ctor_set(v___x_1662_, 2, v___x_1660_);
lean_ctor_set(v___x_1662_, 3, v___x_1661_);
v___x_1663_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69);
v___x_1664_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_1665_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1664_, v_currMacroScope_1593_);
v___x_1666_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__75));
v___x_1667_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1667_, 0, v___x_1596_);
lean_ctor_set(v___x_1667_, 1, v___x_1663_);
lean_ctor_set(v___x_1667_, 2, v___x_1665_);
lean_ctor_set(v___x_1667_, 3, v___x_1666_);
v___x_1668_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77);
v___x_1669_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_1670_ = l_Lean_addMacroScope(v_quotContext_1592_, v___x_1669_, v_currMacroScope_1593_);
v___x_1671_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__90));
v___x_1672_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1672_, 0, v___x_1596_);
lean_ctor_set(v___x_1672_, 1, v___x_1668_);
lean_ctor_set(v___x_1672_, 2, v___x_1670_);
lean_ctor_set(v___x_1672_, 3, v___x_1671_);
v___x_1673_ = l_Lean_Syntax_node1(v___x_1596_, v___x_1604_, v___x_1672_);
v___x_1674_ = l_Lean_Syntax_node2(v___x_1596_, v___x_1597_, v___x_1667_, v___x_1673_);
v___x_1675_ = l_Lean_Syntax_node3(v___x_1596_, v___x_1605_, v___x_1615_, v___x_1674_, v___x_1638_);
v___x_1676_ = l_Lean_Syntax_node4(v___x_1596_, v___x_1604_, v___x_1652_, v___x_1657_, v___x_1662_, v___x_1675_);
v___x_1677_ = l_Lean_Syntax_node2(v___x_1596_, v___x_1597_, v___x_1644_, v___x_1676_);
v___x_1678_ = l_Lean_Syntax_node3(v___x_1596_, v___x_1605_, v___x_1615_, v___x_1677_, v___x_1638_);
v___x_1679_ = l_Lean_Syntax_node2(v___x_1596_, v___x_1604_, v___x_1639_, v___x_1678_);
v___x_1680_ = l_Lean_Syntax_node2(v___x_1596_, v___x_1597_, v___x_1603_, v___x_1679_);
v___x_1681_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1681_, 0, v___x_1680_);
lean_ctor_set(v___x_1681_, 1, v_a_1586_);
return v___x_1681_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1___boxed(lean_object* v_x_1682_, lean_object* v_a_1683_, lean_object* v_a_1684_){
_start:
{
lean_object* v_res_1685_; 
v_res_1685_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termMS__1(v_x_1682_, v_a_1683_, v_a_1684_);
lean_dec_ref(v_a_1683_);
return v_res_1685_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__Heads__Fz__mstar__1(lean_object* v_x_1686_, lean_object* v_a_1687_, lean_object* v_a_1688_){
_start:
{
lean_object* v___x_1689_; uint8_t v___x_1690_; 
v___x_1689_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
lean_inc(v_x_1686_);
v___x_1690_ = l_Lean_Syntax_isOfKind(v_x_1686_, v___x_1689_);
if (v___x_1690_ == 0)
{
lean_object* v___x_1691_; lean_object* v___x_1692_; 
lean_dec(v_x_1686_);
v___x_1691_ = lean_box(0);
v___x_1692_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1692_, 0, v___x_1691_);
lean_ctor_set(v___x_1692_, 1, v_a_1688_);
return v___x_1692_;
}
else
{
lean_object* v___x_1693_; lean_object* v___x_1694_; lean_object* v___x_1695_; uint8_t v___x_1696_; 
v___x_1693_ = lean_unsigned_to_nat(0u);
v___x_1694_ = l_Lean_Syntax_getArg(v_x_1686_, v___x_1693_);
v___x_1695_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__AttnNet__numbering__1___closed__1));
lean_inc(v___x_1694_);
v___x_1696_ = l_Lean_Syntax_isOfKind(v___x_1694_, v___x_1695_);
if (v___x_1696_ == 0)
{
lean_object* v___x_1697_; lean_object* v___x_1698_; 
lean_dec(v___x_1694_);
lean_dec(v_x_1686_);
v___x_1697_ = lean_box(0);
v___x_1698_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1698_, 0, v___x_1697_);
lean_ctor_set(v___x_1698_, 1, v_a_1688_);
return v___x_1698_;
}
else
{
lean_object* v___x_1699_; lean_object* v___x_1700_; lean_object* v___x_1701_; uint8_t v___x_1702_; 
v___x_1699_ = lean_unsigned_to_nat(1u);
v___x_1700_ = l_Lean_Syntax_getArg(v_x_1686_, v___x_1699_);
lean_dec(v_x_1686_);
v___x_1701_ = lean_unsigned_to_nat(2u);
lean_inc(v___x_1700_);
v___x_1702_ = l_Lean_Syntax_matchesNull(v___x_1700_, v___x_1701_);
if (v___x_1702_ == 0)
{
lean_object* v___x_1703_; lean_object* v___x_1704_; 
lean_dec(v___x_1700_);
lean_dec(v___x_1694_);
v___x_1703_ = lean_box(0);
v___x_1704_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1704_, 0, v___x_1703_);
lean_ctor_set(v___x_1704_, 1, v_a_1688_);
return v___x_1704_;
}
else
{
lean_object* v___x_1705_; uint8_t v___x_1706_; 
v___x_1705_ = l_Lean_Syntax_getArg(v___x_1700_, v___x_1693_);
lean_inc(v___x_1705_);
v___x_1706_ = l_Lean_Syntax_isOfKind(v___x_1705_, v___x_1689_);
if (v___x_1706_ == 0)
{
lean_object* v___x_1707_; lean_object* v___x_1708_; 
lean_dec(v___x_1705_);
lean_dec(v___x_1700_);
lean_dec(v___x_1694_);
v___x_1707_ = lean_box(0);
v___x_1708_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1708_, 0, v___x_1707_);
lean_ctor_set(v___x_1708_, 1, v_a_1688_);
return v___x_1708_;
}
else
{
lean_object* v___x_1709_; lean_object* v___x_1710_; uint8_t v___x_1711_; 
v___x_1709_ = l_Lean_Syntax_getArg(v___x_1705_, v___x_1693_);
v___x_1710_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__7));
v___x_1711_ = l_Lean_Syntax_matchesIdent(v___x_1709_, v___x_1710_);
lean_dec(v___x_1709_);
if (v___x_1711_ == 0)
{
lean_object* v___x_1712_; lean_object* v___x_1713_; 
lean_dec(v___x_1705_);
lean_dec(v___x_1700_);
lean_dec(v___x_1694_);
v___x_1712_ = lean_box(0);
v___x_1713_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1713_, 0, v___x_1712_);
lean_ctor_set(v___x_1713_, 1, v_a_1688_);
return v___x_1713_;
}
else
{
lean_object* v___x_1714_; lean_object* v___x_1715_; uint8_t v___x_1716_; 
v___x_1714_ = l_Lean_Syntax_getArg(v___x_1705_, v___x_1699_);
lean_dec(v___x_1705_);
v___x_1715_ = lean_unsigned_to_nat(3u);
lean_inc(v___x_1714_);
v___x_1716_ = l_Lean_Syntax_matchesNull(v___x_1714_, v___x_1715_);
if (v___x_1716_ == 0)
{
lean_object* v___x_1717_; lean_object* v___x_1718_; 
lean_dec(v___x_1714_);
lean_dec(v___x_1700_);
lean_dec(v___x_1694_);
v___x_1717_ = lean_box(0);
v___x_1718_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1718_, 0, v___x_1717_);
lean_ctor_set(v___x_1718_, 1, v_a_1688_);
return v___x_1718_;
}
else
{
lean_object* v___x_1719_; lean_object* v___x_1720_; uint8_t v___x_1721_; 
v___x_1719_ = l_Lean_Syntax_getArg(v___x_1714_, v___x_1693_);
v___x_1720_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__15));
v___x_1721_ = l_Lean_Syntax_matchesIdent(v___x_1719_, v___x_1720_);
lean_dec(v___x_1719_);
if (v___x_1721_ == 0)
{
lean_object* v___x_1722_; lean_object* v___x_1723_; 
lean_dec(v___x_1714_);
lean_dec(v___x_1700_);
lean_dec(v___x_1694_);
v___x_1722_ = lean_box(0);
v___x_1723_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1723_, 0, v___x_1722_);
lean_ctor_set(v___x_1723_, 1, v_a_1688_);
return v___x_1723_;
}
else
{
lean_object* v___x_1724_; lean_object* v___x_1725_; uint8_t v___x_1726_; 
v___x_1724_ = l_Lean_Syntax_getArg(v___x_1714_, v___x_1699_);
v___x_1725_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__33));
v___x_1726_ = l_Lean_Syntax_matchesIdent(v___x_1724_, v___x_1725_);
lean_dec(v___x_1724_);
if (v___x_1726_ == 0)
{
lean_object* v___x_1727_; lean_object* v___x_1728_; 
lean_dec(v___x_1714_);
lean_dec(v___x_1700_);
lean_dec(v___x_1694_);
v___x_1727_ = lean_box(0);
v___x_1728_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1728_, 0, v___x_1727_);
lean_ctor_set(v___x_1728_, 1, v_a_1688_);
return v___x_1728_;
}
else
{
lean_object* v___x_1729_; lean_object* v___x_1730_; lean_object* v___x_1731_; uint8_t v___x_1732_; 
v___x_1729_ = l_Lean_Syntax_getArg(v___x_1714_, v___x_1701_);
lean_dec(v___x_1714_);
v___x_1730_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_1731_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_1732_ = l_Lean_Syntax_matchesLit(v___x_1729_, v___x_1730_, v___x_1731_);
lean_dec(v___x_1729_);
if (v___x_1732_ == 0)
{
lean_object* v___x_1733_; lean_object* v___x_1734_; 
lean_dec(v___x_1700_);
lean_dec(v___x_1694_);
v___x_1733_ = lean_box(0);
v___x_1734_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1734_, 0, v___x_1733_);
lean_ctor_set(v___x_1734_, 1, v_a_1688_);
return v___x_1734_;
}
else
{
lean_object* v___x_1735_; uint8_t v___x_1736_; 
v___x_1735_ = l_Lean_Syntax_getArg(v___x_1700_, v___x_1699_);
lean_dec(v___x_1700_);
lean_inc(v___x_1735_);
v___x_1736_ = l_Lean_Syntax_isOfKind(v___x_1735_, v___x_1689_);
if (v___x_1736_ == 0)
{
lean_object* v___x_1737_; lean_object* v___x_1738_; 
lean_dec(v___x_1735_);
lean_dec(v___x_1694_);
v___x_1737_ = lean_box(0);
v___x_1738_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1738_, 0, v___x_1737_);
lean_ctor_set(v___x_1738_, 1, v_a_1688_);
return v___x_1738_;
}
else
{
lean_object* v___x_1739_; lean_object* v___x_1740_; uint8_t v___x_1741_; 
v___x_1739_ = l_Lean_Syntax_getArg(v___x_1735_, v___x_1693_);
v___x_1740_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
v___x_1741_ = l_Lean_Syntax_matchesIdent(v___x_1739_, v___x_1740_);
lean_dec(v___x_1739_);
if (v___x_1741_ == 0)
{
lean_object* v___x_1742_; lean_object* v___x_1743_; 
lean_dec(v___x_1735_);
lean_dec(v___x_1694_);
v___x_1742_ = lean_box(0);
v___x_1743_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1743_, 0, v___x_1742_);
lean_ctor_set(v___x_1743_, 1, v_a_1688_);
return v___x_1743_;
}
else
{
lean_object* v___x_1744_; lean_object* v___x_1745_; uint8_t v___x_1746_; 
v___x_1744_ = l_Lean_Syntax_getArg(v___x_1735_, v___x_1699_);
lean_dec(v___x_1735_);
v___x_1745_ = lean_unsigned_to_nat(4u);
lean_inc(v___x_1744_);
v___x_1746_ = l_Lean_Syntax_matchesNull(v___x_1744_, v___x_1745_);
if (v___x_1746_ == 0)
{
lean_object* v___x_1747_; lean_object* v___x_1748_; 
lean_dec(v___x_1744_);
lean_dec(v___x_1694_);
v___x_1747_ = lean_box(0);
v___x_1748_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1748_, 0, v___x_1747_);
lean_ctor_set(v___x_1748_, 1, v_a_1688_);
return v___x_1748_;
}
else
{
lean_object* v___x_1749_; lean_object* v___x_1750_; uint8_t v___x_1751_; 
v___x_1749_ = l_Lean_Syntax_getArg(v___x_1744_, v___x_1693_);
v___x_1750_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
lean_inc(v___x_1749_);
v___x_1751_ = l_Lean_Syntax_isOfKind(v___x_1749_, v___x_1750_);
if (v___x_1751_ == 0)
{
lean_object* v___x_1752_; lean_object* v___x_1753_; 
lean_dec(v___x_1749_);
lean_dec(v___x_1744_);
lean_dec(v___x_1694_);
v___x_1752_ = lean_box(0);
v___x_1753_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1753_, 0, v___x_1752_);
lean_ctor_set(v___x_1753_, 1, v_a_1688_);
return v___x_1753_;
}
else
{
lean_object* v___x_1754_; lean_object* v___x_1755_; uint8_t v___x_1756_; 
v___x_1754_ = l_Lean_Syntax_getArg(v___x_1749_, v___x_1699_);
v___x_1755_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_1756_ = l_Lean_Syntax_matchesIdent(v___x_1754_, v___x_1755_);
lean_dec(v___x_1754_);
if (v___x_1756_ == 0)
{
lean_object* v___x_1757_; lean_object* v___x_1758_; 
lean_dec(v___x_1749_);
lean_dec(v___x_1744_);
lean_dec(v___x_1694_);
v___x_1757_ = lean_box(0);
v___x_1758_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1758_, 0, v___x_1757_);
lean_ctor_set(v___x_1758_, 1, v_a_1688_);
return v___x_1758_;
}
else
{
lean_object* v___x_1759_; uint8_t v___x_1760_; 
v___x_1759_ = l_Lean_Syntax_getArg(v___x_1749_, v___x_1715_);
lean_dec(v___x_1749_);
v___x_1760_ = l_Lean_Syntax_matchesLit(v___x_1759_, v___x_1730_, v___x_1731_);
lean_dec(v___x_1759_);
if (v___x_1760_ == 0)
{
lean_object* v___x_1761_; lean_object* v___x_1762_; 
lean_dec(v___x_1744_);
lean_dec(v___x_1694_);
v___x_1761_ = lean_box(0);
v___x_1762_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1762_, 0, v___x_1761_);
lean_ctor_set(v___x_1762_, 1, v_a_1688_);
return v___x_1762_;
}
else
{
lean_object* v___x_1763_; lean_object* v___x_1764_; uint8_t v___x_1765_; 
v___x_1763_ = l_Lean_Syntax_getArg(v___x_1744_, v___x_1699_);
v___x_1764_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_1765_ = l_Lean_Syntax_matchesIdent(v___x_1763_, v___x_1764_);
lean_dec(v___x_1763_);
if (v___x_1765_ == 0)
{
lean_object* v___x_1766_; lean_object* v___x_1767_; 
lean_dec(v___x_1744_);
lean_dec(v___x_1694_);
v___x_1766_ = lean_box(0);
v___x_1767_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1767_, 0, v___x_1766_);
lean_ctor_set(v___x_1767_, 1, v_a_1688_);
return v___x_1767_;
}
else
{
lean_object* v___x_1768_; lean_object* v___x_1769_; uint8_t v___x_1770_; 
v___x_1768_ = l_Lean_Syntax_getArg(v___x_1744_, v___x_1701_);
v___x_1769_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_1770_ = l_Lean_Syntax_matchesIdent(v___x_1768_, v___x_1769_);
lean_dec(v___x_1768_);
if (v___x_1770_ == 0)
{
lean_object* v___x_1771_; lean_object* v___x_1772_; 
lean_dec(v___x_1744_);
lean_dec(v___x_1694_);
v___x_1771_ = lean_box(0);
v___x_1772_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1772_, 0, v___x_1771_);
lean_ctor_set(v___x_1772_, 1, v_a_1688_);
return v___x_1772_;
}
else
{
lean_object* v___x_1773_; uint8_t v___x_1774_; 
v___x_1773_ = l_Lean_Syntax_getArg(v___x_1744_, v___x_1715_);
lean_dec(v___x_1744_);
lean_inc(v___x_1773_);
v___x_1774_ = l_Lean_Syntax_isOfKind(v___x_1773_, v___x_1689_);
if (v___x_1774_ == 0)
{
lean_object* v___x_1775_; lean_object* v___x_1776_; 
lean_dec(v___x_1773_);
lean_dec(v___x_1694_);
v___x_1775_ = lean_box(0);
v___x_1776_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1776_, 0, v___x_1775_);
lean_ctor_set(v___x_1776_, 1, v_a_1688_);
return v___x_1776_;
}
else
{
lean_object* v___x_1777_; lean_object* v___x_1778_; uint8_t v___x_1779_; 
v___x_1777_ = l_Lean_Syntax_getArg(v___x_1773_, v___x_1693_);
v___x_1778_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_1779_ = l_Lean_Syntax_matchesIdent(v___x_1777_, v___x_1778_);
lean_dec(v___x_1777_);
if (v___x_1779_ == 0)
{
lean_object* v___x_1780_; lean_object* v___x_1781_; 
lean_dec(v___x_1773_);
lean_dec(v___x_1694_);
v___x_1780_ = lean_box(0);
v___x_1781_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1781_, 0, v___x_1780_);
lean_ctor_set(v___x_1781_, 1, v_a_1688_);
return v___x_1781_;
}
else
{
lean_object* v___x_1782_; uint8_t v___x_1783_; 
v___x_1782_ = l_Lean_Syntax_getArg(v___x_1773_, v___x_1699_);
lean_dec(v___x_1773_);
lean_inc(v___x_1782_);
v___x_1783_ = l_Lean_Syntax_matchesNull(v___x_1782_, v___x_1699_);
if (v___x_1783_ == 0)
{
lean_object* v___x_1784_; lean_object* v___x_1785_; 
lean_dec(v___x_1782_);
lean_dec(v___x_1694_);
v___x_1784_ = lean_box(0);
v___x_1785_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1785_, 0, v___x_1784_);
lean_ctor_set(v___x_1785_, 1, v_a_1688_);
return v___x_1785_;
}
else
{
lean_object* v___x_1786_; lean_object* v___x_1787_; uint8_t v___x_1788_; 
v___x_1786_ = l_Lean_Syntax_getArg(v___x_1782_, v___x_1693_);
lean_dec(v___x_1782_);
v___x_1787_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_1788_ = l_Lean_Syntax_matchesIdent(v___x_1786_, v___x_1787_);
lean_dec(v___x_1786_);
if (v___x_1788_ == 0)
{
lean_object* v___x_1789_; lean_object* v___x_1790_; 
lean_dec(v___x_1694_);
v___x_1789_ = lean_box(0);
v___x_1790_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1790_, 0, v___x_1789_);
lean_ctor_set(v___x_1790_, 1, v_a_1688_);
return v___x_1790_;
}
else
{
lean_object* v_ref_1791_; uint8_t v___x_1792_; lean_object* v___x_1793_; lean_object* v___x_1794_; lean_object* v___x_1795_; lean_object* v___x_1796_; lean_object* v___x_1797_; lean_object* v___x_1798_; 
v_ref_1791_ = l_Lean_replaceRef(v___x_1694_, v_a_1687_);
lean_dec(v___x_1694_);
v___x_1792_ = 0;
v___x_1793_ = l_Lean_SourceInfo_fromRef(v_ref_1791_, v___x_1792_);
lean_dec(v_ref_1791_);
v___x_1794_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__1));
v___x_1795_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termMS___closed__2));
lean_inc(v___x_1793_);
v___x_1796_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1796_, 0, v___x_1793_);
lean_ctor_set(v___x_1796_, 1, v___x_1795_);
v___x_1797_ = l_Lean_Syntax_node1(v___x_1793_, v___x_1794_, v___x_1796_);
v___x_1798_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1798_, 0, v___x_1797_);
lean_ctor_set(v___x_1798_, 1, v_a_1688_);
return v___x_1798_;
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
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__Heads__Fz__mstar__1___boxed(lean_object* v_x_1799_, lean_object* v_a_1800_, lean_object* v_a_1801_){
_start:
{
lean_object* v_res_1802_; 
v_res_1802_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______unexpand__TensorEngine__Programs__Heads__Fz__mstar__1(v_x_1799_, v_a_1800_, v_a_1801_);
lean_dec(v_a_1800_);
return v_res_1802_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__18(void){
_start:
{
lean_object* v___x_1865_; lean_object* v___x_1866_; 
v___x_1865_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__17));
v___x_1866_ = l_String_toRawSubstring_x27(v___x_1865_);
return v___x_1866_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1(lean_object* v_x_1879_, lean_object* v_a_1880_, lean_object* v_a_1881_){
_start:
{
lean_object* v___x_1882_; lean_object* v___x_1883_; uint8_t v___x_1884_; 
v___x_1882_ = lean_box(0);
v___x_1883_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_termInpN___closed__1));
v___x_1884_ = l_Lean_Syntax_isOfKind(v_x_1879_, v___x_1883_);
if (v___x_1884_ == 0)
{
lean_object* v___x_1885_; lean_object* v___x_1886_; 
v___x_1885_ = lean_box(1);
v___x_1886_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_1886_, 0, v___x_1885_);
lean_ctor_set(v___x_1886_, 1, v_a_1881_);
return v___x_1886_;
}
else
{
lean_object* v_quotContext_1887_; lean_object* v_currMacroScope_1888_; lean_object* v_ref_1889_; uint8_t v___x_1890_; lean_object* v___x_1891_; lean_object* v___x_1892_; lean_object* v___x_1893_; lean_object* v___x_1894_; lean_object* v___x_1895_; lean_object* v___x_1896_; lean_object* v___x_1897_; lean_object* v___x_1898_; lean_object* v___x_1899_; lean_object* v___x_1900_; lean_object* v___x_1901_; lean_object* v___x_1902_; lean_object* v___x_1903_; lean_object* v___x_1904_; lean_object* v___x_1905_; lean_object* v___x_1906_; lean_object* v___x_1907_; lean_object* v___x_1908_; lean_object* v___x_1909_; lean_object* v___x_1910_; lean_object* v___x_1911_; lean_object* v___x_1912_; lean_object* v___x_1913_; lean_object* v___x_1914_; lean_object* v___x_1915_; lean_object* v___x_1916_; lean_object* v___x_1917_; lean_object* v___x_1918_; lean_object* v___x_1919_; lean_object* v___x_1920_; lean_object* v___x_1921_; lean_object* v___x_1922_; lean_object* v___x_1923_; lean_object* v___x_1924_; lean_object* v___x_1925_; lean_object* v___x_1926_; lean_object* v___x_1927_; lean_object* v___x_1928_; lean_object* v___x_1929_; lean_object* v___x_1930_; lean_object* v___x_1931_; lean_object* v___x_1932_; lean_object* v___x_1933_; lean_object* v___x_1934_; lean_object* v___x_1935_; lean_object* v___x_1936_; lean_object* v___x_1937_; lean_object* v___x_1938_; lean_object* v___x_1939_; lean_object* v___x_1940_; lean_object* v___x_1941_; lean_object* v___x_1942_; lean_object* v___x_1943_; lean_object* v___x_1944_; lean_object* v___x_1945_; lean_object* v___x_1946_; lean_object* v___x_1947_; lean_object* v___x_1948_; lean_object* v___x_1949_; lean_object* v___x_1950_; lean_object* v___x_1951_; lean_object* v___x_1952_; lean_object* v___x_1953_; lean_object* v___x_1954_; lean_object* v___x_1955_; lean_object* v___x_1956_; lean_object* v___x_1957_; lean_object* v___x_1958_; lean_object* v___x_1959_; lean_object* v___x_1960_; 
v_quotContext_1887_ = lean_ctor_get(v_a_1880_, 1);
v_currMacroScope_1888_ = lean_ctor_get(v_a_1880_, 2);
v_ref_1889_ = lean_ctor_get(v_a_1880_, 5);
v___x_1890_ = 0;
v___x_1891_ = l_Lean_SourceInfo_fromRef(v_ref_1889_, v___x_1890_);
v___x_1892_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__1));
v___x_1893_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__45));
v___x_1894_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__47));
v___x_1895_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__8));
lean_inc_n(v___x_1891_, 23);
v___x_1896_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1896_, 0, v___x_1891_);
lean_ctor_set(v___x_1896_, 1, v___x_1895_);
v___x_1897_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__49));
v___x_1898_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__51);
lean_inc_n(v_currMacroScope_1888_, 8);
lean_inc_n(v_quotContext_1887_, 8);
v___x_1899_ = l_Lean_addMacroScope(v_quotContext_1887_, v___x_1882_, v_currMacroScope_1888_);
v___x_1900_ = lean_box(0);
v___x_1901_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__5));
v___x_1902_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1902_, 0, v___x_1891_);
lean_ctor_set(v___x_1902_, 1, v___x_1898_);
lean_ctor_set(v___x_1902_, 2, v___x_1899_);
lean_ctor_set(v___x_1902_, 3, v___x_1901_);
v___x_1903_ = l_Lean_Syntax_node1(v___x_1891_, v___x_1897_, v___x_1902_);
lean_inc_ref(v___x_1896_);
v___x_1904_ = l_Lean_Syntax_node2(v___x_1891_, v___x_1894_, v___x_1896_, v___x_1903_);
v___x_1905_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__4));
v___x_1906_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__1);
v___x_1907_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__2));
v___x_1908_ = l_Lean_addMacroScope(v_quotContext_1887_, v___x_1907_, v_currMacroScope_1888_);
v___x_1909_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__7));
v___x_1910_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1910_, 0, v___x_1891_);
lean_ctor_set(v___x_1910_, 1, v___x_1906_);
lean_ctor_set(v___x_1910_, 2, v___x_1908_);
lean_ctor_set(v___x_1910_, 3, v___x_1909_);
v___x_1911_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12));
v___x_1912_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__7));
v___x_1913_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__10);
v___x_1914_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__11));
v___x_1915_ = l_Lean_addMacroScope(v_quotContext_1887_, v___x_1914_, v_currMacroScope_1888_);
v___x_1916_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1916_, 0, v___x_1891_);
lean_ctor_set(v___x_1916_, 1, v___x_1913_);
lean_ctor_set(v___x_1916_, 2, v___x_1915_);
lean_ctor_set(v___x_1916_, 3, v___x_1900_);
v___x_1917_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__12));
v___x_1918_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1918_, 0, v___x_1891_);
lean_ctor_set(v___x_1918_, 1, v___x_1917_);
v___x_1919_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__47));
v___x_1920_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__48));
v___x_1921_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1921_, 0, v___x_1891_);
lean_ctor_set(v___x_1921_, 1, v___x_1920_);
v___x_1922_ = l_Lean_Syntax_node1(v___x_1891_, v___x_1919_, v___x_1921_);
v___x_1923_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__13));
v___x_1924_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1924_, 0, v___x_1891_);
lean_ctor_set(v___x_1924_, 1, v___x_1923_);
lean_inc_ref_n(v___x_1924_, 2);
v___x_1925_ = l_Lean_Syntax_node5(v___x_1891_, v___x_1912_, v___x_1896_, v___x_1916_, v___x_1918_, v___x_1922_, v___x_1924_);
v___x_1926_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__15);
v___x_1927_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__16));
v___x_1928_ = l_Lean_addMacroScope(v_quotContext_1887_, v___x_1927_, v_currMacroScope_1888_);
v___x_1929_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__9));
v___x_1930_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1930_, 0, v___x_1891_);
lean_ctor_set(v___x_1930_, 1, v___x_1926_);
lean_ctor_set(v___x_1930_, 2, v___x_1928_);
lean_ctor_set(v___x_1930_, 3, v___x_1929_);
v___x_1931_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__30);
v___x_1932_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__31));
v___x_1933_ = l_Lean_addMacroScope(v_quotContext_1887_, v___x_1932_, v_currMacroScope_1888_);
v___x_1934_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__11));
v___x_1935_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1935_, 0, v___x_1891_);
lean_ctor_set(v___x_1935_, 1, v___x_1931_);
lean_ctor_set(v___x_1935_, 2, v___x_1933_);
lean_ctor_set(v___x_1935_, 3, v___x_1934_);
v___x_1936_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__69);
v___x_1937_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__72));
v___x_1938_ = l_Lean_addMacroScope(v_quotContext_1887_, v___x_1937_, v_currMacroScope_1888_);
v___x_1939_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__13));
v___x_1940_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1940_, 0, v___x_1891_);
lean_ctor_set(v___x_1940_, 1, v___x_1936_);
lean_ctor_set(v___x_1940_, 2, v___x_1938_);
lean_ctor_set(v___x_1940_, 3, v___x_1939_);
v___x_1941_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__77);
v___x_1942_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termSP__1___closed__78));
v___x_1943_ = l_Lean_addMacroScope(v_quotContext_1887_, v___x_1942_, v_currMacroScope_1888_);
v___x_1944_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__15));
v___x_1945_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1945_, 0, v___x_1891_);
lean_ctor_set(v___x_1945_, 1, v___x_1941_);
lean_ctor_set(v___x_1945_, 2, v___x_1943_);
lean_ctor_set(v___x_1945_, 3, v___x_1944_);
v___x_1946_ = l_Lean_Syntax_node1(v___x_1891_, v___x_1911_, v___x_1945_);
v___x_1947_ = l_Lean_Syntax_node2(v___x_1891_, v___x_1905_, v___x_1940_, v___x_1946_);
lean_inc(v___x_1904_);
v___x_1948_ = l_Lean_Syntax_node3(v___x_1891_, v___x_1893_, v___x_1904_, v___x_1947_, v___x_1924_);
v___x_1949_ = l_Lean_Syntax_node4(v___x_1891_, v___x_1911_, v___x_1925_, v___x_1930_, v___x_1935_, v___x_1948_);
v___x_1950_ = l_Lean_Syntax_node2(v___x_1891_, v___x_1905_, v___x_1910_, v___x_1949_);
v___x_1951_ = l_Lean_Syntax_node3(v___x_1891_, v___x_1893_, v___x_1904_, v___x_1950_, v___x_1924_);
v___x_1952_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__16));
v___x_1953_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_1953_, 0, v___x_1891_);
lean_ctor_set(v___x_1953_, 1, v___x_1952_);
v___x_1954_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__18, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__18_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__18);
v___x_1955_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__19));
v___x_1956_ = l_Lean_addMacroScope(v_quotContext_1887_, v___x_1955_, v_currMacroScope_1888_);
v___x_1957_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___closed__22));
v___x_1958_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_1958_, 0, v___x_1891_);
lean_ctor_set(v___x_1958_, 1, v___x_1954_);
lean_ctor_set(v___x_1958_, 2, v___x_1956_);
lean_ctor_set(v___x_1958_, 3, v___x_1957_);
v___x_1959_ = l_Lean_Syntax_node3(v___x_1891_, v___x_1892_, v___x_1951_, v___x_1953_, v___x_1958_);
v___x_1960_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_1960_, 0, v___x_1959_);
lean_ctor_set(v___x_1960_, 1, v_a_1881_);
return v___x_1960_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1___boxed(lean_object* v_x_1961_, lean_object* v_a_1962_, lean_object* v_a_1963_){
_start:
{
lean_object* v_res_1964_; 
v_res_1964_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termInpN__1(v_x_1961_, v_a_1962_, v_a_1963_);
lean_dec_ref(v_a_1962_);
return v_res_1964_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_attnInp_match__1_splitter___redArg(lean_object* v_x_1965_, lean_object* v_x_1966_, lean_object* v_h__1_1967_, lean_object* v_h__2_1968_, lean_object* v_h__3_1969_, lean_object* v_h__4_1970_, lean_object* v_h__5_1971_, lean_object* v_h__6_1972_){
_start:
{
switch(lean_obj_tag(v_x_1965_))
{
case 3:
{
lean_object* v_p_1973_; lean_object* v___x_1974_; 
lean_dec(v_h__6_1972_);
lean_dec(v_h__5_1971_);
lean_dec(v_h__4_1970_);
lean_dec(v_h__3_1969_);
lean_dec(v_h__2_1968_);
v_p_1973_ = lean_ctor_get(v_x_1965_, 0);
lean_inc(v_p_1973_);
lean_dec_ref_known(v_x_1965_, 1);
v___x_1974_ = lean_apply_2(v_h__1_1967_, v_p_1973_, v_x_1966_);
return v___x_1974_;
}
case 4:
{
lean_object* v_p_1975_; lean_object* v___x_1976_; 
lean_dec(v_h__6_1972_);
lean_dec(v_h__5_1971_);
lean_dec(v_h__4_1970_);
lean_dec(v_h__3_1969_);
lean_dec(v_h__1_1967_);
v_p_1975_ = lean_ctor_get(v_x_1965_, 0);
lean_inc(v_p_1975_);
lean_dec_ref_known(v_x_1965_, 1);
v___x_1976_ = lean_apply_2(v_h__2_1968_, v_p_1975_, v_x_1966_);
return v___x_1976_;
}
case 5:
{
lean_object* v_p_1977_; lean_object* v___x_1978_; 
lean_dec(v_h__6_1972_);
lean_dec(v_h__5_1971_);
lean_dec(v_h__4_1970_);
lean_dec(v_h__2_1968_);
lean_dec(v_h__1_1967_);
v_p_1977_ = lean_ctor_get(v_x_1965_, 0);
lean_inc(v_p_1977_);
lean_dec_ref_known(v_x_1965_, 1);
v___x_1978_ = lean_apply_2(v_h__3_1969_, v_p_1977_, v_x_1966_);
return v___x_1978_;
}
case 8:
{
lean_object* v_t_1979_; lean_object* v_p_1980_; lean_object* v___x_1981_; 
lean_dec(v_h__6_1972_);
lean_dec(v_h__5_1971_);
lean_dec(v_h__3_1969_);
lean_dec(v_h__2_1968_);
lean_dec(v_h__1_1967_);
v_t_1979_ = lean_ctor_get(v_x_1965_, 0);
lean_inc(v_t_1979_);
v_p_1980_ = lean_ctor_get(v_x_1965_, 1);
lean_inc(v_p_1980_);
lean_dec_ref_known(v_x_1965_, 2);
v___x_1981_ = lean_apply_3(v_h__4_1970_, v_t_1979_, v_p_1980_, v_x_1966_);
return v___x_1981_;
}
case 11:
{
lean_object* v_t_1982_; lean_object* v_p_1983_; lean_object* v___x_1984_; 
lean_dec(v_h__6_1972_);
lean_dec(v_h__4_1970_);
lean_dec(v_h__3_1969_);
lean_dec(v_h__2_1968_);
lean_dec(v_h__1_1967_);
v_t_1982_ = lean_ctor_get(v_x_1965_, 0);
lean_inc(v_t_1982_);
v_p_1983_ = lean_ctor_get(v_x_1965_, 1);
lean_inc(v_p_1983_);
lean_dec_ref_known(v_x_1965_, 2);
v___x_1984_ = lean_apply_3(v_h__5_1971_, v_t_1982_, v_p_1983_, v_x_1966_);
return v___x_1984_;
}
default: 
{
lean_object* v___x_1985_; 
lean_dec(v_h__5_1971_);
lean_dec(v_h__4_1970_);
lean_dec(v_h__3_1969_);
lean_dec(v_h__2_1968_);
lean_dec(v_h__1_1967_);
v___x_1985_ = lean_apply_7(v_h__6_1972_, v_x_1965_, v_x_1966_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_1985_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_attnInp_match__1_splitter(lean_object* v_S_1986_, lean_object* v_d_1987_, lean_object* v_T_1988_, lean_object* v_motive_1989_, lean_object* v_x_1990_, lean_object* v_x_1991_, lean_object* v_h__1_1992_, lean_object* v_h__2_1993_, lean_object* v_h__3_1994_, lean_object* v_h__4_1995_, lean_object* v_h__5_1996_, lean_object* v_h__6_1997_){
_start:
{
switch(lean_obj_tag(v_x_1990_))
{
case 3:
{
lean_object* v_p_1998_; lean_object* v___x_1999_; 
lean_dec(v_h__6_1997_);
lean_dec(v_h__5_1996_);
lean_dec(v_h__4_1995_);
lean_dec(v_h__3_1994_);
lean_dec(v_h__2_1993_);
v_p_1998_ = lean_ctor_get(v_x_1990_, 0);
lean_inc(v_p_1998_);
lean_dec_ref_known(v_x_1990_, 1);
v___x_1999_ = lean_apply_2(v_h__1_1992_, v_p_1998_, v_x_1991_);
return v___x_1999_;
}
case 4:
{
lean_object* v_p_2000_; lean_object* v___x_2001_; 
lean_dec(v_h__6_1997_);
lean_dec(v_h__5_1996_);
lean_dec(v_h__4_1995_);
lean_dec(v_h__3_1994_);
lean_dec(v_h__1_1992_);
v_p_2000_ = lean_ctor_get(v_x_1990_, 0);
lean_inc(v_p_2000_);
lean_dec_ref_known(v_x_1990_, 1);
v___x_2001_ = lean_apply_2(v_h__2_1993_, v_p_2000_, v_x_1991_);
return v___x_2001_;
}
case 5:
{
lean_object* v_p_2002_; lean_object* v___x_2003_; 
lean_dec(v_h__6_1997_);
lean_dec(v_h__5_1996_);
lean_dec(v_h__4_1995_);
lean_dec(v_h__2_1993_);
lean_dec(v_h__1_1992_);
v_p_2002_ = lean_ctor_get(v_x_1990_, 0);
lean_inc(v_p_2002_);
lean_dec_ref_known(v_x_1990_, 1);
v___x_2003_ = lean_apply_2(v_h__3_1994_, v_p_2002_, v_x_1991_);
return v___x_2003_;
}
case 8:
{
lean_object* v_t_2004_; lean_object* v_p_2005_; lean_object* v___x_2006_; 
lean_dec(v_h__6_1997_);
lean_dec(v_h__5_1996_);
lean_dec(v_h__3_1994_);
lean_dec(v_h__2_1993_);
lean_dec(v_h__1_1992_);
v_t_2004_ = lean_ctor_get(v_x_1990_, 0);
lean_inc(v_t_2004_);
v_p_2005_ = lean_ctor_get(v_x_1990_, 1);
lean_inc(v_p_2005_);
lean_dec_ref_known(v_x_1990_, 2);
v___x_2006_ = lean_apply_3(v_h__4_1995_, v_t_2004_, v_p_2005_, v_x_1991_);
return v___x_2006_;
}
case 11:
{
lean_object* v_t_2007_; lean_object* v_p_2008_; lean_object* v___x_2009_; 
lean_dec(v_h__6_1997_);
lean_dec(v_h__4_1995_);
lean_dec(v_h__3_1994_);
lean_dec(v_h__2_1993_);
lean_dec(v_h__1_1992_);
v_t_2007_ = lean_ctor_get(v_x_1990_, 0);
lean_inc(v_t_2007_);
v_p_2008_ = lean_ctor_get(v_x_1990_, 1);
lean_inc(v_p_2008_);
lean_dec_ref_known(v_x_1990_, 2);
v___x_2009_ = lean_apply_3(v_h__5_1996_, v_t_2007_, v_p_2008_, v_x_1991_);
return v___x_2009_;
}
default: 
{
lean_object* v___x_2010_; 
lean_dec(v_h__5_1996_);
lean_dec(v_h__4_1995_);
lean_dec(v_h__3_1994_);
lean_dec(v_h__2_1993_);
lean_dec(v_h__1_1992_);
v___x_2010_ = lean_apply_7(v_h__6_1997_, v_x_1990_, v_x_1991_, lean_box(0), lean_box(0), lean_box(0), lean_box(0), lean_box(0));
return v___x_2010_;
}
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_attnInp_match__1_splitter___boxed(lean_object* v_S_2011_, lean_object* v_d_2012_, lean_object* v_T_2013_, lean_object* v_motive_2014_, lean_object* v_x_2015_, lean_object* v_x_2016_, lean_object* v_h__1_2017_, lean_object* v_h__2_2018_, lean_object* v_h__3_2019_, lean_object* v_h__4_2020_, lean_object* v_h__5_2021_, lean_object* v_h__6_2022_){
_start:
{
lean_object* v_res_2023_; 
v_res_2023_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_attnInp_match__1_splitter(v_S_2011_, v_d_2012_, v_T_2013_, v_motive_2014_, v_x_2015_, v_x_2016_, v_h__1_2017_, v_h__2_2018_, v_h__3_2019_, v_h__4_2020_, v_h__5_2021_, v_h__6_2022_);
lean_dec(v_T_2013_);
lean_dec(v_d_2012_);
lean_dec(v_S_2011_);
return v_res_2023_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__5(void){
_start:
{
lean_object* v___x_2050_; 
v___x_2050_ = l_Array_mkArray0(lean_box(0));
return v___x_2050_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__11(void){
_start:
{
lean_object* v___x_2060_; lean_object* v___x_2061_; 
v___x_2060_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__10));
v___x_2061_ = l_String_toRawSubstring_x27(v___x_2060_);
return v___x_2061_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__19(void){
_start:
{
lean_object* v___x_2080_; lean_object* v___x_2081_; 
v___x_2080_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__18));
v___x_2081_ = l_String_toRawSubstring_x27(v___x_2080_);
return v___x_2081_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__26(void){
_start:
{
lean_object* v___x_2099_; lean_object* v___x_2100_; 
v___x_2099_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__25));
v___x_2100_ = l_String_toRawSubstring_x27(v___x_2099_);
return v___x_2100_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__33(void){
_start:
{
lean_object* v___x_2118_; lean_object* v___x_2119_; 
v___x_2118_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__32));
v___x_2119_ = l_String_toRawSubstring_x27(v___x_2118_);
return v___x_2119_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__40(void){
_start:
{
lean_object* v___x_2137_; lean_object* v___x_2138_; 
v___x_2137_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__39));
v___x_2138_ = l_String_toRawSubstring_x27(v___x_2137_);
return v___x_2138_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__47(void){
_start:
{
lean_object* v___x_2156_; lean_object* v___x_2157_; 
v___x_2156_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__46));
v___x_2157_ = l_String_toRawSubstring_x27(v___x_2156_);
return v___x_2157_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__54(void){
_start:
{
lean_object* v___x_2175_; lean_object* v___x_2176_; 
v___x_2175_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__53));
v___x_2176_ = l_String_toRawSubstring_x27(v___x_2175_);
return v___x_2176_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__61(void){
_start:
{
lean_object* v___x_2194_; lean_object* v___x_2195_; 
v___x_2194_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__60));
v___x_2195_ = l_String_toRawSubstring_x27(v___x_2194_);
return v___x_2195_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__68(void){
_start:
{
lean_object* v___x_2213_; lean_object* v___x_2214_; 
v___x_2213_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__67));
v___x_2214_ = l_String_toRawSubstring_x27(v___x_2213_);
return v___x_2214_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__75(void){
_start:
{
lean_object* v___x_2232_; lean_object* v___x_2233_; 
v___x_2232_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__74));
v___x_2233_ = l_String_toRawSubstring_x27(v___x_2232_);
return v___x_2233_;
}
}
static lean_object* _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__82(void){
_start:
{
lean_object* v___x_2251_; lean_object* v___x_2252_; 
v___x_2251_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__81));
v___x_2252_ = l_String_toRawSubstring_x27(v___x_2251_);
return v___x_2252_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1(lean_object* v_x_2270_, lean_object* v_a_2271_, lean_object* v_a_2272_){
_start:
{
lean_object* v___x_2273_; uint8_t v___x_2274_; 
v___x_2273_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2_tacticBsimp___closed__1));
v___x_2274_ = l_Lean_Syntax_isOfKind(v_x_2270_, v___x_2273_);
if (v___x_2274_ == 0)
{
lean_object* v___x_2275_; lean_object* v___x_2276_; 
v___x_2275_ = lean_box(1);
v___x_2276_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_2276_, 0, v___x_2275_);
lean_ctor_set(v___x_2276_, 1, v_a_2272_);
return v___x_2276_;
}
else
{
lean_object* v_quotContext_2277_; lean_object* v_currMacroScope_2278_; lean_object* v_ref_2279_; uint8_t v___x_2280_; lean_object* v___x_2281_; lean_object* v___x_2282_; lean_object* v___x_2283_; lean_object* v___x_2284_; lean_object* v___x_2285_; lean_object* v___x_2286_; lean_object* v___x_2287_; lean_object* v___x_2288_; lean_object* v___x_2289_; lean_object* v___x_2290_; lean_object* v___x_2291_; lean_object* v___x_2292_; lean_object* v___x_2293_; lean_object* v___x_2294_; lean_object* v___x_2295_; lean_object* v___x_2296_; lean_object* v___x_2297_; lean_object* v___x_2298_; lean_object* v___x_2299_; lean_object* v___x_2300_; lean_object* v___x_2301_; lean_object* v___x_2302_; lean_object* v___x_2303_; lean_object* v___x_2304_; lean_object* v___x_2305_; lean_object* v___x_2306_; lean_object* v___x_2307_; lean_object* v___x_2308_; lean_object* v___x_2309_; lean_object* v___x_2310_; lean_object* v___x_2311_; lean_object* v___x_2312_; lean_object* v___x_2313_; lean_object* v___x_2314_; lean_object* v___x_2315_; lean_object* v___x_2316_; lean_object* v___x_2317_; lean_object* v___x_2318_; lean_object* v___x_2319_; lean_object* v___x_2320_; lean_object* v___x_2321_; lean_object* v___x_2322_; lean_object* v___x_2323_; lean_object* v___x_2324_; lean_object* v___x_2325_; lean_object* v___x_2326_; lean_object* v___x_2327_; lean_object* v___x_2328_; lean_object* v___x_2329_; lean_object* v___x_2330_; lean_object* v___x_2331_; lean_object* v___x_2332_; lean_object* v___x_2333_; lean_object* v___x_2334_; lean_object* v___x_2335_; lean_object* v___x_2336_; lean_object* v___x_2337_; lean_object* v___x_2338_; lean_object* v___x_2339_; lean_object* v___x_2340_; lean_object* v___x_2341_; lean_object* v___x_2342_; lean_object* v___x_2343_; lean_object* v___x_2344_; lean_object* v___x_2345_; lean_object* v___x_2346_; lean_object* v___x_2347_; lean_object* v___x_2348_; lean_object* v___x_2349_; lean_object* v___x_2350_; lean_object* v___x_2351_; lean_object* v___x_2352_; lean_object* v___x_2353_; lean_object* v___x_2354_; lean_object* v___x_2355_; lean_object* v___x_2356_; lean_object* v___x_2357_; lean_object* v___x_2358_; lean_object* v___x_2359_; lean_object* v___x_2360_; lean_object* v___x_2361_; lean_object* v___x_2362_; lean_object* v___x_2363_; lean_object* v___x_2364_; lean_object* v___x_2365_; lean_object* v___x_2366_; lean_object* v___x_2367_; lean_object* v___x_2368_; lean_object* v___x_2369_; lean_object* v___x_2370_; lean_object* v___x_2371_; lean_object* v___x_2372_; lean_object* v___x_2373_; lean_object* v___x_2374_; lean_object* v___x_2375_; lean_object* v___x_2376_; lean_object* v___x_2377_; lean_object* v___x_2378_; lean_object* v___x_2379_; lean_object* v___x_2380_; lean_object* v___x_2381_; lean_object* v___x_2382_; lean_object* v___x_2383_; lean_object* v___x_2384_; lean_object* v___x_2385_; lean_object* v___x_2386_; lean_object* v___x_2387_; lean_object* v___x_2388_; lean_object* v___x_2389_; lean_object* v___x_2390_; lean_object* v___x_2391_; lean_object* v___x_2392_; 
v_quotContext_2277_ = lean_ctor_get(v_a_2271_, 1);
v_currMacroScope_2278_ = lean_ctor_get(v_a_2271_, 2);
v_ref_2279_ = lean_ctor_get(v_a_2271_, 5);
v___x_2280_ = 0;
v___x_2281_ = l_Lean_SourceInfo_fromRef(v_ref_2279_, v___x_2280_);
v___x_2282_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__1));
v___x_2283_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__2));
lean_inc_n(v___x_2281_, 32);
v___x_2284_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_2284_, 0, v___x_2281_);
lean_ctor_set(v___x_2284_, 1, v___x_2282_);
v___x_2285_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__4));
v___x_2286_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__termNN__1___closed__12));
v___x_2287_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__5, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__5_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__5);
v___x_2288_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_2288_, 0, v___x_2281_);
lean_ctor_set(v___x_2288_, 1, v___x_2286_);
lean_ctor_set(v___x_2288_, 2, v___x_2287_);
lean_inc_ref_n(v___x_2288_, 24);
v___x_2289_ = l_Lean_Syntax_node1(v___x_2281_, v___x_2285_, v___x_2288_);
v___x_2290_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__6));
v___x_2291_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_2291_, 0, v___x_2281_);
lean_ctor_set(v___x_2291_, 1, v___x_2290_);
v___x_2292_ = l_Lean_Syntax_node1(v___x_2281_, v___x_2286_, v___x_2291_);
v___x_2293_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__7));
v___x_2294_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_2294_, 0, v___x_2281_);
lean_ctor_set(v___x_2294_, 1, v___x_2293_);
v___x_2295_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__9));
v___x_2296_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__11, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__11_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__11);
v___x_2297_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__13));
lean_inc_n(v_currMacroScope_2278_, 11);
lean_inc_n(v_quotContext_2277_, 11);
v___x_2298_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2297_, v_currMacroScope_2278_);
v___x_2299_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__16));
v___x_2300_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2300_, 0, v___x_2281_);
lean_ctor_set(v___x_2300_, 1, v___x_2296_);
lean_ctor_set(v___x_2300_, 2, v___x_2298_);
lean_ctor_set(v___x_2300_, 3, v___x_2299_);
v___x_2301_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2300_);
v___x_2302_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__17));
v___x_2303_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_2303_, 0, v___x_2281_);
lean_ctor_set(v___x_2303_, 1, v___x_2302_);
v___x_2304_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__19, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__19_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__19);
v___x_2305_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__21));
v___x_2306_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2305_, v_currMacroScope_2278_);
v___x_2307_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__24));
v___x_2308_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2308_, 0, v___x_2281_);
lean_ctor_set(v___x_2308_, 1, v___x_2304_);
lean_ctor_set(v___x_2308_, 2, v___x_2306_);
lean_ctor_set(v___x_2308_, 3, v___x_2307_);
v___x_2309_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2308_);
v___x_2310_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__26, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__26_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__26);
v___x_2311_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__28));
v___x_2312_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2311_, v_currMacroScope_2278_);
v___x_2313_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__31));
v___x_2314_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2314_, 0, v___x_2281_);
lean_ctor_set(v___x_2314_, 1, v___x_2310_);
lean_ctor_set(v___x_2314_, 2, v___x_2312_);
lean_ctor_set(v___x_2314_, 3, v___x_2313_);
v___x_2315_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2314_);
v___x_2316_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__33, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__33_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__33);
v___x_2317_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__35));
v___x_2318_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2317_, v_currMacroScope_2278_);
v___x_2319_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__38));
v___x_2320_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2320_, 0, v___x_2281_);
lean_ctor_set(v___x_2320_, 1, v___x_2316_);
lean_ctor_set(v___x_2320_, 2, v___x_2318_);
lean_ctor_set(v___x_2320_, 3, v___x_2319_);
v___x_2321_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2320_);
v___x_2322_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__40, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__40_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__40);
v___x_2323_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__42));
v___x_2324_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2323_, v_currMacroScope_2278_);
v___x_2325_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__45));
v___x_2326_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2326_, 0, v___x_2281_);
lean_ctor_set(v___x_2326_, 1, v___x_2322_);
lean_ctor_set(v___x_2326_, 2, v___x_2324_);
lean_ctor_set(v___x_2326_, 3, v___x_2325_);
v___x_2327_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2326_);
v___x_2328_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__47, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__47_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__47);
v___x_2329_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__49));
v___x_2330_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2329_, v_currMacroScope_2278_);
v___x_2331_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__52));
v___x_2332_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2332_, 0, v___x_2281_);
lean_ctor_set(v___x_2332_, 1, v___x_2328_);
lean_ctor_set(v___x_2332_, 2, v___x_2330_);
lean_ctor_set(v___x_2332_, 3, v___x_2331_);
v___x_2333_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2332_);
v___x_2334_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__54, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__54_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__54);
v___x_2335_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__56));
v___x_2336_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2335_, v_currMacroScope_2278_);
v___x_2337_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__59));
v___x_2338_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2338_, 0, v___x_2281_);
lean_ctor_set(v___x_2338_, 1, v___x_2334_);
lean_ctor_set(v___x_2338_, 2, v___x_2336_);
lean_ctor_set(v___x_2338_, 3, v___x_2337_);
v___x_2339_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2338_);
v___x_2340_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__61, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__61_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__61);
v___x_2341_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__63));
v___x_2342_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2341_, v_currMacroScope_2278_);
v___x_2343_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__66));
v___x_2344_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2344_, 0, v___x_2281_);
lean_ctor_set(v___x_2344_, 1, v___x_2340_);
lean_ctor_set(v___x_2344_, 2, v___x_2342_);
lean_ctor_set(v___x_2344_, 3, v___x_2343_);
v___x_2345_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2344_);
v___x_2346_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__68, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__68_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__68);
v___x_2347_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__70));
v___x_2348_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2347_, v_currMacroScope_2278_);
v___x_2349_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__73));
v___x_2350_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2350_, 0, v___x_2281_);
lean_ctor_set(v___x_2350_, 1, v___x_2346_);
lean_ctor_set(v___x_2350_, 2, v___x_2348_);
lean_ctor_set(v___x_2350_, 3, v___x_2349_);
v___x_2351_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2350_);
v___x_2352_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__75, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__75_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__75);
v___x_2353_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__77));
v___x_2354_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2353_, v_currMacroScope_2278_);
v___x_2355_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__80));
v___x_2356_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2356_, 0, v___x_2281_);
lean_ctor_set(v___x_2356_, 1, v___x_2352_);
lean_ctor_set(v___x_2356_, 2, v___x_2354_);
lean_ctor_set(v___x_2356_, 3, v___x_2355_);
v___x_2357_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2356_);
v___x_2358_ = lean_obj_once(&lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__82, &lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__82_once, _init_lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__82);
v___x_2359_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__84));
v___x_2360_ = l_Lean_addMacroScope(v_quotContext_2277_, v___x_2359_, v_currMacroScope_2278_);
v___x_2361_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__87));
v___x_2362_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_2362_, 0, v___x_2281_);
lean_ctor_set(v___x_2362_, 1, v___x_2358_);
lean_ctor_set(v___x_2362_, 2, v___x_2360_);
lean_ctor_set(v___x_2362_, 3, v___x_2361_);
v___x_2363_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2295_, v___x_2288_, v___x_2288_, v___x_2362_);
v___x_2364_ = lean_unsigned_to_nat(21u);
v___x_2365_ = lean_mk_empty_array_with_capacity(v___x_2364_);
v___x_2366_ = lean_array_push(v___x_2365_, v___x_2301_);
lean_inc_ref_n(v___x_2303_, 9);
v___x_2367_ = lean_array_push(v___x_2366_, v___x_2303_);
v___x_2368_ = lean_array_push(v___x_2367_, v___x_2309_);
v___x_2369_ = lean_array_push(v___x_2368_, v___x_2303_);
v___x_2370_ = lean_array_push(v___x_2369_, v___x_2315_);
v___x_2371_ = lean_array_push(v___x_2370_, v___x_2303_);
v___x_2372_ = lean_array_push(v___x_2371_, v___x_2321_);
v___x_2373_ = lean_array_push(v___x_2372_, v___x_2303_);
v___x_2374_ = lean_array_push(v___x_2373_, v___x_2327_);
v___x_2375_ = lean_array_push(v___x_2374_, v___x_2303_);
v___x_2376_ = lean_array_push(v___x_2375_, v___x_2333_);
v___x_2377_ = lean_array_push(v___x_2376_, v___x_2303_);
v___x_2378_ = lean_array_push(v___x_2377_, v___x_2339_);
v___x_2379_ = lean_array_push(v___x_2378_, v___x_2303_);
v___x_2380_ = lean_array_push(v___x_2379_, v___x_2345_);
v___x_2381_ = lean_array_push(v___x_2380_, v___x_2303_);
v___x_2382_ = lean_array_push(v___x_2381_, v___x_2351_);
v___x_2383_ = lean_array_push(v___x_2382_, v___x_2303_);
v___x_2384_ = lean_array_push(v___x_2383_, v___x_2357_);
v___x_2385_ = lean_array_push(v___x_2384_, v___x_2303_);
v___x_2386_ = lean_array_push(v___x_2385_, v___x_2363_);
v___x_2387_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_2387_, 0, v___x_2281_);
lean_ctor_set(v___x_2387_, 1, v___x_2286_);
lean_ctor_set(v___x_2387_, 2, v___x_2386_);
v___x_2388_ = ((lean_object*)(lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___closed__88));
v___x_2389_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_2389_, 0, v___x_2281_);
lean_ctor_set(v___x_2389_, 1, v___x_2388_);
v___x_2390_ = l_Lean_Syntax_node3(v___x_2281_, v___x_2286_, v___x_2294_, v___x_2387_, v___x_2389_);
v___x_2391_ = l_Lean_Syntax_node6(v___x_2281_, v___x_2283_, v___x_2284_, v___x_2289_, v___x_2288_, v___x_2292_, v___x_2390_, v___x_2288_);
v___x_2392_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_2392_, 0, v___x_2391_);
lean_ctor_set(v___x_2392_, 1, v_a_2272_);
return v___x_2392_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1___boxed(lean_object* v_x_2393_, lean_object* v_a_2394_, lean_object* v_a_2395_){
_start:
{
lean_object* v_res_2396_; 
v_res_2396_ = lp_TensorEngine___private_TensorEngine_Proofs_AttentionLimit_Gram2_0__TensorEngine_Programs_AttnNet_Gm2___aux__TensorEngine__Proofs__AttentionLimit__Gram2______macroRules____private__TensorEngine__Proofs__AttentionLimit__Gram2__0__TensorEngine__Programs__AttnNet__Gm2__tacticBsimp__1(v_x_2393_, v_a_2394_, v_a_2395_);
lean_dec_ref(v_a_2394_);
return v_res_2396_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Chain(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Pos(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Recon(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Gram2(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Chain(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Pos(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_AttentionLimit_Recon(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
