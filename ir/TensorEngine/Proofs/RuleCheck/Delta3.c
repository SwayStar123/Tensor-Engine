// Lean compiler output
// Module: TensorEngine.Proofs.RuleCheck.Delta3
// Imports: public import Init public meta import Init public import TensorEngine.Proofs.RuleCheck.BackwardBasic public import TensorEngine.Proofs.RuleCheck.ConcreteAttnRule public import TensorEngine.Proofs.RuleCheck.Delta2Basic public import TensorEngine.Proofs.RuleCheck.Forward2Basic public import TensorEngine.Proofs.RuleCheck.Forward3Basic public import TensorEngine.Proofs.RuleCheck.Present public import TensorEngine.Proofs.RuleCheck.ScaleRule public import TensorEngine.Rules.Delta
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
lean_object* l_Lean_Name_mkStr4(lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_String_toRawSubstring_x27(lean_object*);
lean_object* l_Lean_Name_mkStr2(lean_object*, lean_object*);
lean_object* l_Array_mkArray0(lean_object*);
lean_object* l_Lean_Name_mkStr1(lean_object*);
lean_object* l_Lean_Name_mkStr3(lean_object*, lean_object*, lean_object*);
uint8_t l_Lean_Syntax_isOfKind(lean_object*, lean_object*);
lean_object* l_Lean_Syntax_getArg(lean_object*, lean_object*);
lean_object* l_Lean_SourceInfo_fromRef(lean_object*, uint8_t);
lean_object* l_Lean_Syntax_node1(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node3(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_addMacroScope(lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node5(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node6(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
lean_object* l_Lean_Syntax_node2(lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "TensorEngine"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "Rules"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 16, .m_capacity = 16, .m_length = 15, .m_data = "tacticTerms_ok_"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__2_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__3_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__0_value),LEAN_SCALAR_PTR_LITERAL(208, 113, 196, 196, 144, 25, 2, 3)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__3_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__3_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__1_value),LEAN_SCALAR_PTR_LITERAL(140, 112, 5, 199, 137, 242, 220, 159)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__3_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__2_value),LEAN_SCALAR_PTR_LITERAL(210, 181, 31, 14, 213, 240, 26, 17)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__3_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "andthen"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__4_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__4_value),LEAN_SCALAR_PTR_LITERAL(40, 255, 78, 30, 143, 119, 117, 174)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "terms_ok "};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 8, .m_other = 1, .m_tag = 6}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__6_value),LEAN_SCALAR_PTR_LITERAL(0, 0, 0, 0, 0, 0, 0, 0)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "ident"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__8_value),LEAN_SCALAR_PTR_LITERAL(52, 159, 208, 51, 14, 60, 6, 71)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__9_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__9_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 2}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__5_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__7_value),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__10_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__11_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*3 + 0, .m_other = 3, .m_tag = 3}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__3_value),((lean_object*)(((size_t)(1022) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__11_value)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__12_value;
LEAN_EXPORT const lean_object* lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok__ = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__12_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "Lean"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Parser"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "Tactic"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 6, .m_capacity = 6, .m_length = 5, .m_data = "paren"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__3 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__3_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__3_value),LEAN_SCALAR_PTR_LITERAL(117, 253, 122, 28, 77, 248, 149, 120)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "("};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__5 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__5_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "tacticSeq"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__6 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__6_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__6_value),LEAN_SCALAR_PTR_LITERAL(212, 140, 85, 215, 241, 69, 7, 118)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "tacticSeq1Indented"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__8 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__8_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__8_value),LEAN_SCALAR_PTR_LITERAL(223, 90, 160, 238, 133, 180, 23, 239)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "null"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__10 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__10_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__10_value),LEAN_SCALAR_PTR_LITERAL(24, 58, 49, 223, 146, 207, 197, 136)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__11 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__11_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "simp"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__12 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__12_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__12_value),LEAN_SCALAR_PTR_LITERAL(50, 13, 241, 145, 67, 153, 105, 177)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "optConfig"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__14 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__14_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__14_value),LEAN_SCALAR_PTR_LITERAL(137, 208, 10, 74, 108, 50, 106, 48)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__16_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__16;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "only"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__17 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__17_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "["};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__18 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__18_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 10, .m_capacity = 10, .m_length = 9, .m_data = "simpLemma"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__19 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__19_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__19_value),LEAN_SCALAR_PTR_LITERAL(38, 215, 101, 250, 181, 108, 118, 102)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__21_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ","};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__21 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__21_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__22_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 14, .m_capacity = 14, .m_length = 13, .m_data = "List.map_cons"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__22 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__22_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__23_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__23;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__24_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 5, .m_capacity = 5, .m_length = 4, .m_data = "List"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__24 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__24_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__25_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 9, .m_capacity = 9, .m_length = 8, .m_data = "map_cons"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__25 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__25_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__26_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(245, 188, 225, 225, 165, 5, 251, 132)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__26_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__26_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__25_value),LEAN_SCALAR_PTR_LITERAL(180, 78, 99, 221, 163, 61, 107, 32)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__26 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__26_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__27_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__26_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__27 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__27_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__28_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__27_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__28 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__28_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__29_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 13, .m_capacity = 13, .m_length = 12, .m_data = "List.map_nil"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__29 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__29_value;
static lean_once_cell_t lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__30_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__30;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__31_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 8, .m_capacity = 8, .m_length = 7, .m_data = "map_nil"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__31 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__31_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__32_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__24_value),LEAN_SCALAR_PTR_LITERAL(245, 188, 225, 225, 165, 5, 251, 132)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__32_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__32_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__31_value),LEAN_SCALAR_PTR_LITERAL(156, 21, 28, 106, 45, 176, 44, 249)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__32 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__32_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__33_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__32_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__33 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__33_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__34_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__33_value),((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__34 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__34_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__35_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = "]"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__35 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__35_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__36_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ";"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__36 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__36_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__37_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 7, .m_capacity = 7, .m_length = 6, .m_data = "decide"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__37 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__37_value;
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38_value_aux_0 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1)),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__0_value),LEAN_SCALAR_PTR_LITERAL(70, 193, 83, 126, 233, 67, 208, 165)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38_value_aux_1 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38_value_aux_0),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__1_value),LEAN_SCALAR_PTR_LITERAL(103, 136, 125, 166, 167, 98, 71, 111)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38_value_aux_2 = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38_value_aux_1),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__2_value),LEAN_SCALAR_PTR_LITERAL(166, 58, 35, 182, 187, 130, 147, 254)}};
static const lean_ctor_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 8, .m_other = 2, .m_tag = 1}, .m_objs = {((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38_value_aux_2),((lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__37_value),LEAN_SCALAR_PTR_LITERAL(53, 158, 1, 232, 101, 200, 191, 197)}};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38_value;
static const lean_string_object lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__39_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 2, .m_capacity = 2, .m_length = 1, .m_data = ")"};
static const lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__39 = (const lean_object*)&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__39_value;
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___boxed(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta3_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta3_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__16(void){
_start:
{
lean_object* v___x_66_; 
v___x_66_ = l_Array_mkArray0(lean_box(0));
return v___x_66_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__23(void){
_start:
{
lean_object* v___x_77_; lean_object* v___x_78_; 
v___x_77_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__22));
v___x_78_ = l_String_toRawSubstring_x27(v___x_77_);
return v___x_78_;
}
}
static lean_object* _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__30(void){
_start:
{
lean_object* v___x_91_; lean_object* v___x_92_; 
v___x_91_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__29));
v___x_92_ = l_String_toRawSubstring_x27(v___x_91_);
return v___x_92_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1(lean_object* v_x_112_, lean_object* v_a_113_, lean_object* v_a_114_){
_start:
{
lean_object* v___x_115_; uint8_t v___x_116_; 
v___x_115_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules_tacticTerms__ok___00__closed__3));
lean_inc(v_x_112_);
v___x_116_ = l_Lean_Syntax_isOfKind(v_x_112_, v___x_115_);
if (v___x_116_ == 0)
{
lean_object* v___x_117_; lean_object* v___x_118_; 
lean_dec(v_x_112_);
v___x_117_ = lean_box(1);
v___x_118_ = lean_alloc_ctor(1, 2, 0);
lean_ctor_set(v___x_118_, 0, v___x_117_);
lean_ctor_set(v___x_118_, 1, v_a_114_);
return v___x_118_;
}
else
{
lean_object* v_quotContext_119_; lean_object* v_currMacroScope_120_; lean_object* v_ref_121_; lean_object* v___x_122_; lean_object* v___x_123_; uint8_t v___x_124_; lean_object* v___x_125_; lean_object* v___x_126_; lean_object* v___x_127_; lean_object* v___x_128_; lean_object* v___x_129_; lean_object* v___x_130_; lean_object* v___x_131_; lean_object* v___x_132_; lean_object* v___x_133_; lean_object* v___x_134_; lean_object* v___x_135_; lean_object* v___x_136_; lean_object* v___x_137_; lean_object* v___x_138_; lean_object* v___x_139_; lean_object* v___x_140_; lean_object* v___x_141_; lean_object* v___x_142_; lean_object* v___x_143_; lean_object* v___x_144_; lean_object* v___x_145_; lean_object* v___x_146_; lean_object* v___x_147_; lean_object* v___x_148_; lean_object* v___x_149_; lean_object* v___x_150_; lean_object* v___x_151_; lean_object* v___x_152_; lean_object* v___x_153_; lean_object* v___x_154_; lean_object* v___x_155_; lean_object* v___x_156_; lean_object* v___x_157_; lean_object* v___x_158_; lean_object* v___x_159_; lean_object* v___x_160_; lean_object* v___x_161_; lean_object* v___x_162_; lean_object* v___x_163_; lean_object* v___x_164_; lean_object* v___x_165_; lean_object* v___x_166_; lean_object* v___x_167_; lean_object* v___x_168_; lean_object* v___x_169_; lean_object* v___x_170_; lean_object* v___x_171_; lean_object* v___x_172_; lean_object* v___x_173_; lean_object* v___x_174_; lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_177_; 
v_quotContext_119_ = lean_ctor_get(v_a_113_, 1);
v_currMacroScope_120_ = lean_ctor_get(v_a_113_, 2);
v_ref_121_ = lean_ctor_get(v_a_113_, 5);
v___x_122_ = lean_unsigned_to_nat(1u);
v___x_123_ = l_Lean_Syntax_getArg(v_x_112_, v___x_122_);
lean_dec(v_x_112_);
v___x_124_ = 0;
v___x_125_ = l_Lean_SourceInfo_fromRef(v_ref_121_, v___x_124_);
v___x_126_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__4));
v___x_127_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__5));
lean_inc_n(v___x_125_, 24);
v___x_128_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_128_, 0, v___x_125_);
lean_ctor_set(v___x_128_, 1, v___x_127_);
v___x_129_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__7));
v___x_130_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__9));
v___x_131_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__11));
v___x_132_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__12));
v___x_133_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__13));
v___x_134_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_134_, 0, v___x_125_);
lean_ctor_set(v___x_134_, 1, v___x_132_);
v___x_135_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__15));
v___x_136_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__16, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__16_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__16);
v___x_137_ = lean_alloc_ctor(1, 3, 0);
lean_ctor_set(v___x_137_, 0, v___x_125_);
lean_ctor_set(v___x_137_, 1, v___x_131_);
lean_ctor_set(v___x_137_, 2, v___x_136_);
lean_inc_ref_n(v___x_137_, 8);
v___x_138_ = l_Lean_Syntax_node1(v___x_125_, v___x_135_, v___x_137_);
v___x_139_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__17));
v___x_140_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_140_, 0, v___x_125_);
lean_ctor_set(v___x_140_, 1, v___x_139_);
v___x_141_ = l_Lean_Syntax_node1(v___x_125_, v___x_131_, v___x_140_);
v___x_142_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__18));
v___x_143_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_143_, 0, v___x_125_);
lean_ctor_set(v___x_143_, 1, v___x_142_);
v___x_144_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__20));
v___x_145_ = l_Lean_Syntax_node3(v___x_125_, v___x_144_, v___x_137_, v___x_137_, v___x_123_);
v___x_146_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__21));
v___x_147_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_147_, 0, v___x_125_);
lean_ctor_set(v___x_147_, 1, v___x_146_);
v___x_148_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__23, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__23_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__23);
v___x_149_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__26));
lean_inc_n(v_currMacroScope_120_, 2);
lean_inc_n(v_quotContext_119_, 2);
v___x_150_ = l_Lean_addMacroScope(v_quotContext_119_, v___x_149_, v_currMacroScope_120_);
v___x_151_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__28));
v___x_152_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_152_, 0, v___x_125_);
lean_ctor_set(v___x_152_, 1, v___x_148_);
lean_ctor_set(v___x_152_, 2, v___x_150_);
lean_ctor_set(v___x_152_, 3, v___x_151_);
v___x_153_ = l_Lean_Syntax_node3(v___x_125_, v___x_144_, v___x_137_, v___x_137_, v___x_152_);
v___x_154_ = lean_obj_once(&lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__30, &lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__30_once, _init_lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__30);
v___x_155_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__32));
v___x_156_ = l_Lean_addMacroScope(v_quotContext_119_, v___x_155_, v_currMacroScope_120_);
v___x_157_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__34));
v___x_158_ = lean_alloc_ctor(3, 4, 0);
lean_ctor_set(v___x_158_, 0, v___x_125_);
lean_ctor_set(v___x_158_, 1, v___x_154_);
lean_ctor_set(v___x_158_, 2, v___x_156_);
lean_ctor_set(v___x_158_, 3, v___x_157_);
v___x_159_ = l_Lean_Syntax_node3(v___x_125_, v___x_144_, v___x_137_, v___x_137_, v___x_158_);
lean_inc_ref(v___x_147_);
v___x_160_ = l_Lean_Syntax_node5(v___x_125_, v___x_131_, v___x_145_, v___x_147_, v___x_153_, v___x_147_, v___x_159_);
v___x_161_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__35));
v___x_162_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_162_, 0, v___x_125_);
lean_ctor_set(v___x_162_, 1, v___x_161_);
v___x_163_ = l_Lean_Syntax_node3(v___x_125_, v___x_131_, v___x_143_, v___x_160_, v___x_162_);
lean_inc(v___x_138_);
v___x_164_ = l_Lean_Syntax_node6(v___x_125_, v___x_133_, v___x_134_, v___x_138_, v___x_137_, v___x_141_, v___x_163_, v___x_137_);
v___x_165_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__36));
v___x_166_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_166_, 0, v___x_125_);
lean_ctor_set(v___x_166_, 1, v___x_165_);
v___x_167_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__37));
v___x_168_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__38));
v___x_169_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_169_, 0, v___x_125_);
lean_ctor_set(v___x_169_, 1, v___x_167_);
v___x_170_ = l_Lean_Syntax_node2(v___x_125_, v___x_168_, v___x_169_, v___x_138_);
v___x_171_ = l_Lean_Syntax_node3(v___x_125_, v___x_131_, v___x_164_, v___x_166_, v___x_170_);
v___x_172_ = l_Lean_Syntax_node1(v___x_125_, v___x_130_, v___x_171_);
v___x_173_ = l_Lean_Syntax_node1(v___x_125_, v___x_129_, v___x_172_);
v___x_174_ = ((lean_object*)(lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___closed__39));
v___x_175_ = lean_alloc_ctor(2, 2, 0);
lean_ctor_set(v___x_175_, 0, v___x_125_);
lean_ctor_set(v___x_175_, 1, v___x_174_);
v___x_176_ = l_Lean_Syntax_node3(v___x_125_, v___x_126_, v___x_128_, v___x_173_, v___x_175_);
v___x_177_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_177_, 0, v___x_176_);
lean_ctor_set(v___x_177_, 1, v_a_114_);
return v___x_177_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1___boxed(lean_object* v_x_178_, lean_object* v_a_179_, lean_object* v_a_180_){
_start:
{
lean_object* v_res_181_; 
v_res_181_ = lp_TensorEngine_TensorEngine_Rules___aux__TensorEngine__Proofs__RuleCheck__Delta3______macroRules__TensorEngine__Rules__tacticTerms__ok____1(v_x_178_, v_a_179_, v_a_180_);
lean_dec_ref(v_a_179_);
return v_res_181_;
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta3_0__TensorEngine_Rules_Claim_termValue_match__1_splitter___redArg(lean_object* v_x_182_, lean_object* v_h__1_183_, lean_object* v_h__2_184_){
_start:
{
if (lean_obj_tag(v_x_182_) == 0)
{
lean_object* v___x_185_; lean_object* v___x_186_; 
lean_dec(v_h__1_183_);
v___x_185_ = lean_box(0);
v___x_186_ = lean_apply_1(v_h__2_184_, v___x_185_);
return v___x_186_;
}
else
{
lean_object* v_val_187_; lean_object* v_fst_188_; lean_object* v_snd_189_; lean_object* v___x_190_; 
lean_dec(v_h__2_184_);
v_val_187_ = lean_ctor_get(v_x_182_, 0);
lean_inc(v_val_187_);
lean_dec_ref_known(v_x_182_, 1);
v_fst_188_ = lean_ctor_get(v_val_187_, 0);
lean_inc(v_fst_188_);
v_snd_189_ = lean_ctor_get(v_val_187_, 1);
lean_inc(v_snd_189_);
lean_dec(v_val_187_);
v___x_190_ = lean_apply_2(v_h__1_183_, v_fst_188_, v_snd_189_);
return v___x_190_;
}
}
}
LEAN_EXPORT lean_object* lp_TensorEngine___private_TensorEngine_Proofs_RuleCheck_Delta3_0__TensorEngine_Rules_Claim_termValue_match__1_splitter(lean_object* v_motive_191_, lean_object* v_x_192_, lean_object* v_h__1_193_, lean_object* v_h__2_194_){
_start:
{
if (lean_obj_tag(v_x_192_) == 0)
{
lean_object* v___x_195_; lean_object* v___x_196_; 
lean_dec(v_h__1_193_);
v___x_195_ = lean_box(0);
v___x_196_ = lean_apply_1(v_h__2_194_, v___x_195_);
return v___x_196_;
}
else
{
lean_object* v_val_197_; lean_object* v_fst_198_; lean_object* v_snd_199_; lean_object* v___x_200_; 
lean_dec(v_h__2_194_);
v_val_197_ = lean_ctor_get(v_x_192_, 0);
lean_inc(v_val_197_);
lean_dec_ref_known(v_x_192_, 1);
v_fst_198_ = lean_ctor_get(v_val_197_, 0);
lean_inc(v_fst_198_);
v_snd_199_ = lean_ctor_get(v_val_197_, 1);
lean_inc(v_snd_199_);
lean_dec(v_val_197_);
v___x_200_ = lean_apply_2(v_h__1_193_, v_fst_198_, v_snd_199_);
return v___x_200_;
}
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BackwardBasic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteAttnRule(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward3Basic(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Present(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ScaleRule(uint8_t builtin);
lean_object* initialize_TensorEngine_TensorEngine_Rules_Delta(uint8_t builtin);
void lean_initialize();
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta3(uint8_t builtin) {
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
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_BackwardBasic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ConcreteAttnRule(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Delta2Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward2Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Forward3Basic(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_Present(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Proofs_RuleCheck_ScaleRule(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_TensorEngine_TensorEngine_Rules_Delta(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
